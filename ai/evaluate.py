"""Degerlendirme: normal mod (EMA 0.5), klasik derin mod (3x3 + EMA 0.8) ve YZ, ayni karelerde.

  python -m ai.evaluate                                    # sentetik test + guvenlik testleri + PNG
  python -m ai.evaluate --real C:/Users/Dex/.nvg-ai/veri   # Pi'den gelen gercek yiginlar da

Olculer normalize uzayda (siyah = 0, sahnenin %99.5'i = 1). PSNR yuksek = temize yakin.
Guvenlik testleri (tasarimdaki "asla olmamasi gerekenler"):
  kucuk hedef: 3x6 piksellik sonuk hedefin kontrastinin ne kadari korunuyor (1.0 = tam)
  uydurma: duz, karanlik sahnede cikti ne kadar dusuk frekansli "sekil" iceriyor (0 = hic)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

from ai import data as D
from nvg import ai as nai
from nvg import pipeline as pl

ROOT = Path(__file__).resolve().parent.parent
METHODS = ("normal", "derin", "YZ")


def psnr(a, b):
    return float(10 * np.log10(1.0 / max(np.mean((a - b) ** 2), 1e-10)))


def run(den, frames, clean):
    x, t, dp = D.make_sample(frames, clean)
    out = np.clip(den(x[None]), *pl.INPUT_CLIP)
    return {"kare": x[0], "normal": x[1], "derin": dp[0], "YZ": out, "temiz": t[0]}


def synthetic(den, bank, rng, n=24):
    rows = []
    for amp in (1, 2, 4, 8, 16, 32):
        for static in (True, False):
            acc = {m: [] for m in METHODS}
            for _ in range(n):
                frames, clean = D.synth_sequence(bank[rng.integers(len(bank))], rng, size=240,
                                                 amp=float(amp), static=static, targets=False)
                o = run(den, frames, clean)
                for m in METHODS:
                    acc[m].append(psnr(o[m], o["temiz"]))
            rows.append((amp, "sabit" if static else "hareketli", *[np.mean(acc[m]) for m in METHODS]))
    return rows


def small_target(den, rng, n=32):
    res = {}
    for c in (1, 2, 3, 5):
        ret = {m: [] for m in METHODS}
        for _ in range(n):
            img = np.full((320, 320), 0.5, np.float32)
            amp, sw = 8.0, 0.7
            ty, tx = rng.integers(60, 260, 2)
            img[ty:ty + 3, tx:tx + 6] += c * sw / amp
            frames, clean = D.synth_sequence(img, rng, size=240, amp=amp, static=True, sigma_w=sw,
                                             targets=False)
            # synth_sequence rastgele bir kesit alir; hedefi temiz karede bul
            o = run(den, frames, clean)
            tgt = o["temiz"] > np.median(o["temiz"]) + 0.5 * (o["temiz"].max() - np.median(o["temiz"]))
            if tgt.sum() == 0:
                continue
            ring = pl.box_blur(tgt.astype(np.float32), 9) > 0
            ring &= ~(pl.box_blur(tgt.astype(np.float32), 3) > 0)
            true_c = o["temiz"][tgt].mean() - o["temiz"][ring].mean()
            for m in METHODS:
                ret[m].append((o[m][tgt].mean() - o[m][ring].mean()) / true_c)
        res[c] = {m: float(np.mean(v)) for m, v in ret.items()}
    return res


def hallucination(den, rng, n=24):
    """duz sahne + gurultu: ciktidaki dusuk frekansli yapi (7x7 ortalamanin std'si)"""
    res = {}
    for static in (True, False):
        v = {m: [] for m in METHODS}
        for _ in range(n):
            img = np.full((320, 320), 0.5, np.float32)
            frames, clean = D.synth_sequence(img, rng, size=240, amp=0.01, static=static, targets=False)
            o = run(den, frames, clean)
            for m in METHODS:
                v[m].append(float(np.std(pl.box_blur(o[m], 7)[8:-8, 8:-8])))
        res["sabit" if static else "hareketli"] = {m: float(np.mean(x)) for m, x in v.items()}
    return res


def real(den, den_any, paths, rng, n=8):
    """gercek yiginlar: sabit (240x240) ve kafa hareketi benzetilmis (200x200, kaydirma) diziler.
    den_any: her boyutta calisan model (numpy); ONNX modeli sabit 240x240 girdi ister."""
    rows = []
    for st, clean, name in D.load_real_stacks(paths):
        acc = {(mo, m): [] for mo in ("sabit", "hareketli") for m in METHODS}
        for _ in range(n):
            i0 = rng.integers(0, len(st) - D.K + 1)
            o = run(den, [st[i0 + t].astype(np.float32) for t in range(D.K)], clean)
            for m in METHODS:
                acc[("sabit", m)].append(psnr(o[m], o["temiz"]))
            frames, c = D.real_sequence(st, clean, rng, size=200, static=False)
            o = run(den_any, frames, c)
            for m in METHODS:
                acc[("hareketli", m)].append(psnr(o[m], o["temiz"]))
        rows.append((Path(name).stem, {k: float(np.mean(v)) for k, v in acc.items()}))
    return rows


def render(v):
    g = np.clip(v, 0, 1) ** 0.8
    return (np.stack([g * 0.35, g, g * 0.10], axis=-1) * 255).astype(np.uint8)


def save_png(den, bank, rng, path):
    from PIL import Image, ImageDraw
    cases = [(bank[-1], 4.0, True, "sahne, 4 seviye, sabit"),
             (bank[3], 8.0, False, "olu yaprak, 8 seviye, hareketli"),
             (bank[-1], 1.5, True, "cok karanlik, 1.5 seviye, sabit")]
    cols = ("kare", "normal", "derin", "YZ", "temiz")
    pad, top = 6, 22
    sheet = Image.new("RGB", (len(cols) * (240 + pad), len(cases) * (240 + top)), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    for r, (img, amp, static, title) in enumerate(cases):
        frames, clean = D.synth_sequence(img, rng, size=240, amp=amp, static=static, sigma_w=0.7,
                                             targets=False)
        o = run(den, frames, clean)
        y0 = r * (240 + top)
        draw.text((4, y0 + 4), title, fill=(0, 255, 0))
        for c, name in enumerate(cols):
            x0 = c * (240 + pad)
            sheet.paste(Image.fromarray(render(o[name])), (x0, y0 + top))
            draw.text((x0 + 4, y0 + top + 4), name, fill=(255, 255, 255))
    sheet.save(path)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "nvg_denoise.onnx"))
    ap.add_argument("--real", default="")
    ap.add_argument("--hold", default="sag_alt", help="egitimde kullanilmayan (ayrilan) gercek veri bolgesi")
    ap.add_argument("--png", default=str(ROOT / "docs" / "inceleme" / "yz_karsilastirma.png"))
    a = ap.parse_args()

    model = Path(a.model)
    den = nai.load_denoiser(model, model.with_suffix(".npz"), threads=4)
    if den is None:
        raise SystemExit(f"model yuklenemedi: {model} (ve {model.with_suffix('.npz').name}); once ai.train calistir")
    rng = np.random.default_rng(123)
    bank = [b for b in D.build_bank(seed=99, n_dead=24, skimage_set="val") if min(b.shape) >= 280]

    f18 = np.full((240, 240), 18, np.float32)
    x = pl.make_input(f18, f18, f18, 16, 0.2, 0.7)
    t0 = time.perf_counter()
    for _ in range(50):
        den(x)
    print(f"model: {model.name} | {den.name} | PC'de {(time.perf_counter() - t0) / 50 * 1000:.1f} ms/kare\n")

    print("SENTETIK TEST (PSNR dB, yuksek = iyi)")
    print("| sahne araligi (Y seviyesi) | hareket | normal | derin | YZ | YZ - normal |")
    print("|---|---|---|---|---|---|")
    for amp, mot, n_, d_, y_ in synthetic(den, bank, rng):
        print(f"| {amp} | {mot} | {n_:.1f} | {d_:.1f} | {y_:.1f} | {y_ - n_:+.1f} |")

    print("\nKUCUK HEDEF (kontrast koruma, 1.0 = tam; 3x6 piksel, sahne araligi 8, gurultu 0.7)")
    print("| hedef kontrasti (gurultu katlari) | normal | derin | YZ |")
    print("|---|---|---|---|")
    for c, r in small_target(den, rng).items():
        print(f"| {c} | {r['normal']:.2f} | {r['derin']:.2f} | {r['YZ']:.2f} |")

    print("\nUYDURMA (duz karanlik sahnede dusuk frekansli yapi; 0 = hic, dusuk = iyi)")
    print("| hareket | normal | derin | YZ |")
    print("|---|---|---|---|")
    for mot, r in hallucination(den, rng).items():
        print(f"| {mot} | {r['normal']:.3f} | {r['derin']:.3f} | {r['YZ']:.3f} |")

    if a.real:
        paths = sorted(Path(a.real).rglob("*.npz"))
        npz = model.with_suffix(".npz")
        if not npz.exists():                   # hareket testi her boyutta calisan numpy modelini ister
            raise SystemExit(f"--real icin {npz.name} gerekli (ONNX ile ayni disa aktarimdan)")
        rows = real(den, nai.NumpyDenoiser(npz), paths, rng)
        skip = set(D.overlapping_regions(a.hold))
        print(f"\nGERCEK VERI ({len(paths)} yigin; PSNR dB; '*' = ayrilan bolge {a.hold}, "
              f"'~' = onunla ortustugu icin egitime girmeyen {', '.join(sorted(skip)) or '-'})")
        print("| yigin | sabit: normal | derin | YZ | hareketli: normal | derin | YZ |")
        print("|---|---|---|---|---|---|---|")
        for name, r in rows:
            reg = D.region_of(name + ".npz")
            mark = "*" if reg == a.hold else ("~" if reg in skip else "")
            print(f"| {name}{mark} | " + " | ".join(f"{r[(mo, m)]:.1f}" for mo in ("sabit", "hareketli")
                                                    for m in METHODS) + " |")
        groups = (("ayrilan bolge", lambda g: g == a.hold), ("ortusen, egitim disi", lambda g: g in skip),
                  ("egitim bolgeleri", lambda g: g != a.hold and g not in skip))
        for title, sel in groups:
            sub = [r for name, r in rows if sel(D.region_of(name + ".npz"))]
            if sub:
                avg = {k: np.mean([r[k] for r in sub]) for k in sub[0]}
                print(f"| **ortalama, {title}** | " + " | ".join(
                    f"{avg[(mo, m)]:.1f}" for mo in ("sabit", "hareketli") for m in METHODS) + " |")

    if a.png:
        save_png(den, bank, rng, a.png)
        print(f"\ngorsel karsilastirma: {a.png}")


if __name__ == "__main__":
    main()
