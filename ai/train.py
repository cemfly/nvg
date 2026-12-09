"""NvgDenoiser egitimi (PC, PyTorch islemci).

Ornek:
  python -m ai.train --steps 20000 --width 24                         # sentetik veri
  python -m ai.train --real C:/Users/Dex/.nvg-ai/veri --init C:/Users/Dex/.nvg-ai/runs/<ad>/best.pt --steps 6000

Cikti: <out>/best.pt, <out>/log.txt; en iyi model models/nvg_denoise.onnx ve .npz olarak disa aktarilir.
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from ai import data as D
from ai.model import NvgDenoiser, count_params, export, mflops

ROOT = Path(__file__).resolve().parent.parent
WORK = Path.home() / ".nvg-ai"


BANK_VERSION = 2              # banka uretimi degisince artir: eski onbellek kullanilmasin


def bank_file(seed, n_dead, skimage_set):
    WORK.joinpath("data").mkdir(parents=True, exist_ok=True)
    f = WORK / "data" / f"bank_v{BANK_VERSION}_{seed}_{n_dead}_{skimage_set}.npz"
    if not f.exists():
        t0 = time.time()
        bank = D.build_bank(seed, n_dead=n_dead, skimage_set=skimage_set)
        np.savez(f, *bank)
        print(f"banka {f.name}: {len(bank)} goruntu, {time.time() - t0:.0f} sn", flush=True)
    return f


def load_bank(f):
    d = np.load(f)
    return [d[k] for k in d.files]


class Samples(IterableDataset):
    def __init__(self, bank_path, real_paths, real_frac, size, seed):
        self.bank_path, self.real_paths = bank_path, real_paths
        self.real_frac, self.size, self.seed = real_frac, size, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        rng = np.random.default_rng([self.seed, wid, int(time.time())])
        bank = load_bank(self.bank_path)
        real = D.load_real_stacks(self.real_paths) if self.real_paths else []
        while True:
            if real and rng.random() < self.real_frac:
                st, clean, _ = real[rng.integers(len(real))]
                frames, c = D.real_sequence(st, clean, rng, size=self.size)
            else:
                frames, c = D.synth_sequence(bank[rng.integers(len(bank))], rng, size=self.size)
            frames, c = D.augment(frames, c, rng)
            x, tgt, _ = D.make_sample(frames, c)
            yield torch.from_numpy(x), torch.from_numpy(tgt)


def val_set(bank, n, size, seed, real=None):
    rng = np.random.default_rng(seed)
    xs, ts, ds = [], [], []
    for i in range(n):
        if real and i % 2:
            st, clean, _ = real[rng.integers(len(real))]
            frames, c = D.real_sequence(st, clean, rng, size=size)
        else:
            frames, c = D.synth_sequence(bank[rng.integers(len(bank))], rng, size=size)
        x, t, dp = D.make_sample(frames, c)
        xs.append(x), ts.append(t), ds.append(dp)
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ts)), torch.from_numpy(np.stack(ds))


def psnr(a, b):
    mse = torch.mean((a - b) ** 2, dim=(1, 2, 3)).clamp_min(1e-10)
    return float(torch.mean(10 * torch.log10(1.0 / mse)))


def loss_fn(out, t):
    """L1 + hafif kenar (gradyan) terimi. Duz L1 kucuk sonuk yapilari yumusatiyordu; 0.5 agirlik
    ise duz karanlik sahnede gurultuden leke uydurttu (8 Ara olcumu), 0.15'e indirildi."""
    l1 = torch.nn.functional.l1_loss(out, t)
    gx = torch.nn.functional.l1_loss(out[..., :, 1:] - out[..., :, :-1], t[..., :, 1:] - t[..., :, :-1])
    gy = torch.nn.functional.l1_loss(out[..., 1:, :] - out[..., :-1, :], t[..., 1:, :] - t[..., :-1, :])
    return l1 + 0.15 * (gx + gy)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--dilations", default="1,2,1,2")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--n-dead", type=int, default=300)
    ap.add_argument("--real", default="", help="Pi'den gelen .npz yiginlarinin klasoru")
    ap.add_argument("--real-frac", type=float, default=0.6)
    ap.add_argument("--val-region", default="sag_alt",
                    help="dogrulamaya ayrilan gercek veri bolgesi; bu bolgenin hicbir yigini egitimde kullanilmaz")
    ap.add_argument("--init", default="", help="ince ayar icin baslangic agirliklari (.pt)")
    ap.add_argument("--out", default="")
    ap.add_argument("--no-export", action="store_true")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    dil = tuple(int(v) for v in a.dilations.split(","))
    name = a.out or f"w{a.width}_d{''.join(map(str, dil))}_{time.strftime('%m%d_%H%M')}"
    out = WORK / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.txt", "a", encoding="utf-8")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    real_paths = sorted(Path(a.real).rglob("*.npz")) if a.real else []
    train_bank = bank_file(1, a.n_dead, "train")
    val_bank = load_bank(bank_file(2, 60, "val"))
    # dogrulama: butun bir bolge ayrilir; onunla ortusen bolge de egitime girmez
    # ("tam" kare dort ceyregi de icerir, ceyrekler birbiriyle ortusmez)
    real_val_paths = [p for p in real_paths if p.stem.startswith(a.val_region + "_")]
    excluded = set(D.overlapping_regions(a.val_region)) | {a.val_region}
    real_train = [p for p in real_paths if D.region_of(p) not in excluded]
    real_val = D.load_real_stacks(real_val_paths) if real_val_paths else None
    if real_paths and not real_val_paths:
        print(f"uyari: '{a.val_region}' bolgesi yok, gercek veri dogrulamasi yapilmayacak", flush=True)

    model = NvgDenoiser(a.width, dil)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu"))
    say(f"model: genislik {a.width}, genisleme {dil}, {count_params(model)} parametre, "
        f"{mflops(a.width, dil):.0f} MFLOP/kare (240x240) | gercek yigin: egitim {len(real_train)}, "
        f"dogrulama {len(real_val_paths)} ({a.val_region}; egitim disi: {', '.join(sorted(excluded))})")

    vx, vt, vd = val_set(val_bank, 192, 160, seed=7, real=real_val)
    # val_set gercek veri varken tek indislere gercek, cift indislere sentetik koyar
    parts = {"sentetik": slice(0, None, 2), "gercek": slice(1, None, 2)} if real_val else {"sentetik": slice(None)}

    def val_report(out):
        return " | ".join(f"{k} {psnr(out[s], vt[s]):.2f}" for k, s in parts.items())

    say(f"dogrulama dB: EMA (normal mod) [{val_report(vx[:, 1:2])}] | klasik derin [{val_report(vd)}]")

    loader = DataLoader(Samples(train_bank, real_train, a.real_frac, a.size, seed=11),
                        batch_size=a.batch, num_workers=a.workers, persistent_workers=a.workers > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    best, t0, run = -1.0, time.time(), 0.0
    it = iter(loader)
    for step in range(1, a.steps + 1):
        x, t = next(it)
        model.train()
        loss = loss_fn(model(x), t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 200 == 0:
            say(f"adim {step}/{a.steps} kayip {run:.4f} lr {sched.get_last_lr()[0]:.2e} "
                f"{(time.time() - t0) / step:.3f} sn/adim")
        if step % 1000 == 0 or step == a.steps:
            model.eval()
            with torch.no_grad():
                vo = model(vx)
            p = psnr(vo, vt)                    # en iyi secimi: tum dogrulama seti
            tag = ""
            if p > best:
                best = p
                torch.save(model.state_dict(), out / "best.pt")
                tag = " (en iyi)"
            say(f"  dogrulama YZ {p:.2f} dB [{val_report(vo)}]{tag}")
    say(f"bitti: en iyi {best:.2f} dB, {(time.time() - t0) / 60:.1f} dk")
    if not a.no_export:
        model.load_state_dict(torch.load(out / "best.pt", map_location="cpu"))
        (ROOT / "models").mkdir(exist_ok=True)
        export(model, ROOT / "models" / "nvg_denoise.onnx", ROOT / "models" / "nvg_denoise.npz")
        export(model, out / "nvg_denoise.onnx", out / "nvg_denoise.npz")
        say(f"disa aktarildi: models/nvg_denoise.onnx, models/nvg_denoise.npz")


if __name__ == "__main__":
    main()
