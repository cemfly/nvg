"""Hafizali modelin egitimi (RTX 4070). Benzetim de ekran kartinda: sahne + kafa hareketi + pozlama
bulanikligi + bagimsiz nesne + sonuk kucuk hedefler + kamera gurultusu (yarisi gercek kayittan).

  .nvg-ai/venv_gpu/Scripts/python.exe -m ai.memory_train --size 294 --steps 15000
Hedef, o anki karenin gurultusuz halidir (bulanikligi dahil): model keskinlik uydurmaya zorlanmaz.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ai import memory_model as T
from nvg import memory as M
from nvg import pipeline as pl
from nvg import raw

HOME = Path.home() / ".nvg-ai"


def load_bank(path, dev):
    d = np.load(path)
    out = []
    for k in d.files:
        im = torch.from_numpy(d[k].astype(np.float32))[None, None]
        out.append(F.interpolate(im, (320, 320), mode="area" if min(im.shape[-2:]) > 320 else "bilinear"))
    return torch.cat(out).clamp(0, 1).to(dev)


def load_real_noise(path, dev, frames):
    """gercek kayittan gurultu: kare - ortalama, satir duzeltilmis (DN)"""
    s = np.load(path)["planes"][frames].sum(axis=1, dtype=np.uint32).astype(np.float32) / 36
    r = (s - s.mean(axis=0)) * math.sqrt(len(s) / (len(s) - 1))
    return torch.from_numpy(np.stack([pl.row_fix(x) for x in r])).to(dev)


# 14 Ara gezisi. Sinav sahneleri (memory_eval.EXAM) burada olmamali; 013 cekilirken isik degisti, disarida
REAL_SCENES = ("001", "002", "003", "006", "007", "009", "010", "011", "012")
REAL_NOISE = ("009", "010", "012")


def real_sums(scene, name):
    """(N,252,338) tam goruntu, siyah seviye cikarilmis (DN)"""
    return np.load(HOME / "ham" / scene / f"{name}.npz")["planes"].sum(axis=1, dtype=np.uint32).astype(np.float32) / 36 - raw.DARK


def load_real_scenes(dev):
    """gercek karanlik sahnelerin ortalamasi: gercek isik dagilimi, lens keskinligi, karanlikta parlak isiklar.
    Yeniden boyutlanmaz (piksel keskinligi gercek kalsin), 320'ye yansitarak tamamlanir. Parlak isik 1'i asabilir."""
    out = []
    for s in REAL_SCENES:
        m = real_sums(s, "ref" if (HOME / "ham" / s / "ref.npz").exists() else "gece66").mean(axis=0)
        lo, hi = np.percentile(m, [2, 97])
        m = np.float32(np.clip((m - max(lo, 0)) / max(hi - lo, 1e-3), 0, 12))
        m = torch.from_numpy(np.pad(m, ((34, 34), (0, 0)), mode="reflect"))[None, None]
        out += [m[..., :320], m[..., -320:]]
    return torch.cat(out).to(dev)


def load_scene_noise(scene, dev):
    """gurultu bankasina ek: sahnenin parlak yerindeki foton gurultusu okuma gurultusu duzeyine indirilir"""
    out = []
    for name in ("gece66", "gece33"):
        s = real_sums(scene, name)
        m = s.mean(axis=0)
        r = (s - m) * M.READ / np.sqrt(M.SHOT * np.maximum(m, 0) + M.READ ** 2)
        out += [pl.row_fix(np.float32(x)) for x in r]
    return torch.from_numpy(np.stack(out)).to(dev)


class Sim:
    def __init__(self, bank, noise, size, frames, gen, real=None, real_share=0.4):
        self.real, self.real_share = real, real_share
        self.bank, self.noise, self.n, self.t, self.g, self.dev = bank, noise, size, frames, gen, bank.device
        a = torch.arange(size, device=self.dev, dtype=torch.float32)
        self.yy, self.xx = torch.meshgrid(a, a, indexing="ij")

    def u(self, lo, hi, *shape):
        return lo + (hi - lo) * torch.rand(*shape, generator=self.g, device=self.dev)

    def z(self, *shape):
        return torch.randn(*shape, generator=self.g, device=self.dev)

    def p(self, prob, *shape):
        return torch.rand(*shape, generator=self.g, device=self.dev) < prob

    def look(self, scene, off):
        """scene (B,C,S,S), off (B,2): kirpma konumu -> (B,C,n,n)"""
        s = scene.shape[-1]
        gx = (self.xx + off[:, 1, None, None] + 0.5) * 2 / s - 1
        gy = (self.yy + off[:, 0, None, None] + 0.5) * 2 / s - 1
        return F.grid_sample(scene, torch.stack([gx, gy], -1), padding_mode="reflection", align_corners=False)

    def scenes(self, b):
        im = self.bank[torch.randint(len(self.bank), (b,), generator=self.g, device=self.dev)][:, 0]
        if self.real is not None:
            r = self.real[torch.randint(len(self.real), (b,), generator=self.g, device=self.dev)][:, 0]
            im = torch.where(self.p(self.real_share, b, 1, 1), r, im)
        if self.p(0.5, 1):
            im = im.flip(-1)
        if self.real is not None and self.p(0.5, 1):
            im = im.transpose(-1, -2)
        if self.p(0.5, 1):
            im = im.flip(-2)
        return im ** self.u(0.8, 2.5, b, 1, 1)

    def batch(self, b):
        n, t = self.n, self.t
        kind = self.u(0, 1, b)
        amp = torch.where(kind < 0.12, self.u(0.0, 0.6, b),
                          torch.where(kind > 0.92, torch.exp(self.u(math.log(80), math.log(1500), b)),
                                      torch.exp(self.u(math.log(0.6), math.log(80), b))))[:, None, None]
        base = torch.where(self.p(0.5, b), self.u(0, 3, b), torch.zeros(b, device=self.dev))[:, None, None]
        scene = (amp * self.scenes(b) + base).clamp(max=3800)                     # sensor doyumu
        # pozlama telafisi: hep uzun, hep kisa ya da dizi ortasinda gecis
        kc = self.u(0, 1, b)
        sw = torch.randint(2, t, (b,), generator=self.g, device=self.dev)
        tt = torch.arange(t, device=self.dev)[None]
        short = (kc[:, None] < 0.25) | ((kc[:, None] > 0.85) & (tt >= sw[:, None])) | ((kc[:, None] > 0.7) & (kc[:, None] < 0.85) & (tt < sw[:, None]))
        c = 1.0 + short.float()                                                   # (B,T)
        # kafa hareketi (piksel/kare), dur-kalk
        v = self.z(b, 1, 2) * torch.exp(self.u(math.log(0.3), math.log(9), b))[:, None, None] + 0.5 * self.z(b, t, 2).cumsum(1)
        v = v.clamp(-14, 14)
        moving = ~self.p(0.35, b)[:, None] & ((tt >= sw[:, None]) | self.p(0.7, b)[:, None])
        v = v * moving[..., None]
        v = torch.where(self.p(0.5, b)[:, None, None], v, v + 0.15 * self.z(b, t, 2))     # el titremesi
        pos = self.u(0, 320 - n, b, 1, 2) + F.pad(v.cumsum(1), (0, 0, 1, 0))[:, :-1]
        exp = torch.where(short, 0.66, 1.0)[..., None]
        mid = pos + v * exp / 2
        # sonuk kucuk hedefler: 1-6 piksel, 0.5-4 gurultu kati, sahneyle birlikte hareket eder
        tgt = torch.zeros_like(scene)
        yy, xx = torch.arange(320, device=self.dev)[None, :, None], torch.arange(320, device=self.dev)[None, None, :]
        last = mid[:, -1]
        for _ in range(5):
            hw = torch.randint(1, 7, (b, 2), generator=self.g, device=self.dev)
            at = (last + self.u(0, n - 8, b, 2)).round()
            inside = ((yy >= at[:, 0, None, None]) & (yy < (at + hw)[:, 0, None, None]) &
                      (xx >= at[:, 1, None, None]) & (xx < (at + hw)[:, 1, None, None]))
            sd = torch.sqrt(M.SHOT * scene + M.READ ** 2)
            a = self.u(0.5, 4, b) * torch.where(self.p(0.75, b), 1.0, -1.0) * (~self.p(0.3, b))
            scene = torch.where(inside, (scene + a[:, None, None] * sd).clamp(min=0), scene)
            tgt = torch.maximum(tgt, inside.float() * (a != 0)[:, None, None])
        stack = torch.stack([scene, tgt], 1)
        # bagimsiz hareket eden nesne
        other = (amp * self.scenes(b)).clamp(max=3800)
        oc, ov, orad = self.u(0, n, b, 2), self.z(b, 2) * 3, self.u(4, 26, b)
        has = self.p(0.35, b)
        row, fpn = self.u(0, 0.12, b), self.u(0, 0.13, b)
        fixed = self.z(b, n, n) * fpn[:, None, None]
        read = M.READ * self.u(0.93, 1.1, b)
        real = self.p(0.5, b) if self.noise is not None else torch.zeros(b, dtype=torch.bool, device=self.dev)
        rs = []
        if self.noise is not None:
            N, hh, ww = self.noise.shape
            for _ in range(b):
                i, y, x = (int(torch.randint(m, (1,), generator=self.g, device=self.dev)) for m in (N - t + 1, hh - n + 1, ww - n + 1))
                rs.append(self.noise[i:i + t, y:y + n, x:x + n])
            rs = torch.stack(rs)
        clean, noisy, mask = [], [], []
        for k in range(t):
            f = sum(self.look(stack, pos[:, k] + v[:, k] * exp[:, k] * q) for q in (0.1, 0.3, 0.5, 0.7, 0.9)) / 5
            s, w = f[:, 0], f[:, 1]
            o = oc + ov * k - (mid[:, k] - mid[:, 0])
            disc = ((self.yy - o[:, 0, None, None]) ** 2 + (self.xx - o[:, 1, None, None]) ** 2 <= orad[:, None, None] ** 2) & has[:, None, None]
            s = torch.where(disc, self.look(other[:, None], oc - o)[:, 0], s)
            ck = c[:, k, None, None]
            nz = read[:, None, None] * self.z(b, n, n) + row[:, None, None] * self.z(b, n, 1) + fixed
            if self.noise is not None:
                nz = torch.where(real[:, None, None], rs[:, k], nz)
            nz = nz + torch.sqrt(M.SHOT * s.clamp(min=0) / ck) * self.z(b, n, n)
            clean.append(s)
            noisy.append(s + ck * nz)
            mask.append(w)
        return torch.stack(noisy, 1), torch.stack(clean, 1), torch.stack(mask, 1), c, mid


def warp(x, d, fill):
    """x (B,C,H,W), d (B,2) tam sayi: nvg.pipeline.shift_fill'in toplu esi"""
    h, w = x.shape[-2:]
    out = []
    for i, (dy, dx) in enumerate(d.tolist()):
        dy, dx = int(dy), int(dx)
        y = torch.roll(x[i], (dy, dx), (-2, -1))
        m = torch.zeros(h, w, dtype=torch.bool, device=x.device)
        if abs(dy) < h and abs(dx) < w:
            m[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = True
        out.append(torch.where(m, y, fill[i]))
    return torch.stack(out)


def unroll(core, noisy, c, mid, sim, clean=None, warm=0.5):
    """diziyi calistir: (B,T,1,H,W) goruntu ve hafiza, VST biriminde"""
    b, t = noisy.shape[:2]
    cc = lambda k: c[:, k, None, None, None]                                       # noqa: E731
    cur = T.vst(noisy[:, 0, None], cc(0))
    mem, var, hid = cur, torch.ones_like(cur), torch.zeros(b, M.HIDDEN, *cur.shape[-2:], device=cur.device)
    if clean is not None:                                                          # uzun birikmis hafizayla basla
        v0 = torch.exp(sim.u(math.log(0.02), 0.0, b, 1, 1, 1))
        on = sim.p(warm, b, 1, 1, 1)
        mem = torch.where(on, T.vst(clean[:, 0, None], cc(0)) + v0.sqrt() * sim.z(*cur.shape), mem)
        var = torch.where(on, v0, var)
    at = mid[:, 0].clone()
    outs, mems = [], []
    for k in range(t):
        cur = T.vst(noisy[:, k, None], cc(k))
        if k:
            d = (at - mid[:, k]).round()
            at = at - d
            if clean is not None:                                                  # arada bir yanlis hizalama
                bad = sim.p(0.03, b)[:, None] * torch.randint(-3, 4, (b, 2), generator=sim.g, device=at.device)
                d, at = d + bad, at - 0 * bad
            lin = T.unvst(mem, cc(k - 1))
            nv = lambda q: M.SHOT * q * lin.clamp(min=0) + (M.READ * q) ** 2        # noqa: E731
            var = var * nv(cc(k - 1)) / nv(cc(k))
            mem = T.vst(lin, cc(k))
            mem, var, hid = warp(mem, d, cur), warp(var, d, torch.ones_like(var)), warp(hid, d, torch.zeros_like(hid))
            if clean is not None:
                lost = sim.p(0.02, b, 1, 1, 1)
                mem, var, hid = torch.where(lost, cur, mem), torch.where(lost, 1.0, var), torch.where(lost, 0.0, hid)
        out, mem, var, hid = T.step(core, cur, mem, var, hid)
        outs.append(out)
        mems.append(mem)
    return torch.stack(outs, 1), torch.stack(mems, 1)


def loss_fn(out, mem, clean, mask, c, target=3.0):
    tgt = T.vst(clean, c[..., None, None])[:, :, None]
    w = 1 + target * mask[:, :, None]
    e = torch.sqrt((out - tgt) ** 2 + 1e-4)
    g = sum((torch.diff(out, dim=a) - torch.diff(tgt, dim=a)).abs().mean() for a in (-1, -2))
    return (w * e)[:, 1:].mean() + 0.5 * g + 0.15 * (mem - tgt).abs()[:, 1:].mean()


@torch.no_grad()
def validate(core, sim_args, batches=6):
    """sabit tohum; son karelerde goruntu hatasi (gurultu kati), hareketsiz temel: hizali 0.8 ortalama + 3x3"""
    sim = Sim(*sim_args, torch.Generator(sim_args[0].device).manual_seed(7))
    a, b = [], []
    for _ in range(batches):
        noisy, clean, _, c, mid = sim.batch(8)
        out, _ = unroll(core, noisy, c, mid, sim)
        tgt = T.vst(clean, c[..., None, None])[:, :, None]
        ema, at = T.vst(noisy[:, 0, None], c[:, 0, None, None, None]), mid[:, 0].clone()
        for k in range(1, noisy.shape[1]):
            cur = T.vst(noisy[:, k, None], c[:, k, None, None, None])
            ema = T.vst(T.unvst(ema, c[:, k - 1, None, None, None]), c[:, k, None, None, None])
            d = (at - mid[:, k]).round()
            at = at - d
            ema = 0.8 * warp(ema, d, cur) + 0.2 * cur
        deep = F.avg_pool2d(F.pad(ema, (1, 1, 1, 1), mode="replicate"), 3, 1)
        a.append((out[:, -1] - tgt[:, -1]).pow(2).mean().item())
        b.append((deep - tgt[:, -1]).pow(2).mean().item())
    return math.sqrt(np.mean(a)), math.sqrt(np.mean(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="294", choices=T.SIZES)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--frames", type=int, default=14)
    ap.add_argument("--crop", type=int, default=160)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--init")
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--target-weight", type=float, default=3.0, help="sonuk kucuk hedef piksellerinin ek agirligi")
    ap.add_argument("--real", action="store_true", help="14 Ara gezisinin sahneleri ve gurultusuyle de egit")
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(0)
    out = Path(a.out or HOME / "runs" / f"hafiza_{a.size}")
    out.mkdir(parents=True, exist_ok=True)
    bank = load_bank(HOME / "data" / "bank_v2_1_300_train.npz", dev)
    val = load_bank(HOME / "data" / "bank_v2_2_60_val.npz", dev)
    rec = HOME / "ham" / "001" / "gece66.npz"
    noise, vnoise = load_real_noise(rec, dev, slice(0, 220)), load_real_noise(rec, dev, slice(220, 300))
    noise = torch.cat([noise, load_real_noise(rec.with_name("gece33.npz"), dev, slice(None))])
    real = None
    if a.real:
        real = load_real_scenes(dev)
        noise = torch.cat([noise] + [load_scene_noise(s, dev) for s in REAL_NOISE])
    core = T.Core(*T.SIZES[a.size]).to(dev)
    if a.init:
        core.load_state_dict(torch.load(a.init, map_location=dev)["core"])
    print(f"{a.size}: {sum(p.numel() for p in core.parameters())} parametre, banka {len(bank)}", flush=True)
    sim = Sim(bank, noise, a.crop, a.frames, torch.Generator(dev).manual_seed(a.seed), real)
    # agirliklarin kayan ortalamasi: adimdan adima oynamayi siler, kaydedilen ve sinanan model budur
    avg = torch.optim.swa_utils.AveragedModel(core, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    opt = torch.optim.AdamW(core.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 300) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1, i / a.steps)))))
    best, t0, run = 1e9, time.time(), 0.0
    for i in range(1, a.steps + 1):
        noisy, clean, mask, c, mid = sim.batch(a.batch)
        o, m = unroll(core, noisy, c, mid, sim, clean)
        loss = loss_fn(o, m, clean, mask, c, a.target_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        if torch.isfinite(loss):
            opt.step()
            avg.update_parameters(core)
        sched.step()
        run = loss.item() if i == 1 else 0.98 * run + 0.02 * loss.item()
        if i % 500 == 0 or i == a.steps or i == 50:
            e, deep = validate(avg.module, (val, vnoise, a.crop, a.frames))
            ck = {"core": avg.module.state_dict(), "size": a.size, "step": i}
            # dogrulama yalniz yapay sahnelerde: --real ile egitimde son model secilir, karari ai.memory_eval verir
            torch.save(ck, out / "last.pt")
            if i % 4000 == 0:
                torch.save(ck, out / f"adim{i}.pt")
            if e < best:
                best = e
                torch.save(ck, out / "best.pt")
            print(f"{i}: kayip {run:.4f} | dogrulama {e:.4f} (derin {deep:.4f}, en iyi {best:.4f}) | {(time.time() - t0) / i:.3f} sn/adim", flush=True)
    (out / "sonuc.json").write_text(json.dumps({"best": best, "steps": a.steps}))


if __name__ == "__main__":
    main()
