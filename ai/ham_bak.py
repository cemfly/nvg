"""Ham kayitlara toplu bakis: hangileri ayni yer, hangisi oynamis, hangisi bos, sabit desen var mi.

  .nvg-ai/venv313/Scripts/python.exe -m ai.ham_bak [--png cikti.png]
  ... --karanlik 020     lens kapali kayittan models/karanlik.npz yapar
Her kayit icin 240x240 ortalamayi .nvg-ai/ham/ozet.npz dosyasina da yazar.
"""
import sys
from pathlib import Path

import numpy as np

from nvg import pipeline as pl
from nvg import raw

HOME = Path.home() / ".nvg-ai"


def sums(planes):
    """(N,4,252,338) -> (N,240,240) DN, siyah seviye cikarilmamis"""
    return np.float32(raw.planes_to_sums(planes)) / 36


def corr(a, b):
    """ince ayrinti benzerligi (kayma yok varsayilir)"""
    f = lambda x: (x - pl.big_blur(x, 31))[30:-30, 30:-30].ravel()          # noqa: E731
    return float(np.corrcoef(f(a), f(b))[0, 1])


def look(path):
    planes = np.load(path)["planes"]
    s = np.concatenate([sums(planes[i:i + 50]) for i in range(0, len(planes), 50)])
    n = len(s) // 3
    a, b = s[:n].mean(axis=0), s[-n:].mean(axis=0)
    level = s.mean(axis=(1, 2))                                              # isik titremesi / gecen kisi
    t = s - s.mean(axis=0)
    drift = np.abs(a - b) / np.sqrt(2 * s.var(axis=0) / n + 1e-6)
    return {"ort": s.mean(axis=0), "isaret": float(s.mean() - raw.DARK),
            "p1": float(np.percentile(s.mean(axis=0), 1) - raw.DARK), "p99": float(np.percentile(s.mean(axis=0), 99) - raw.DARK),
            "gurultu": float(np.median(t.std(axis=0))), "titreme": float(level.std()),
            "degisen": float((drift > 5).mean())}


def dark_map(scene):
    """66 ve 33 ms haritalarinin ortalamasi (desen ikisinde ayni: 14 Ara 2026, benzerlik 0.90)"""
    m = [np.load(HOME / "ham" / scene / f"karanlik{k}.npz")["mean"] for k in ("66", "33")]
    y, x = (raw.TOP - raw.P_TOP) // raw.BIN, raw.LEFT // raw.BIN
    d = np.mean(m, axis=0)[:, y:y + 240, x:x + 240].sum(axis=0) / 36 - raw.DARK
    np.savez(Path("models") / "karanlik.npz", dn=np.float32(d))
    print(f"models/karanlik.npz: ortalama {d.mean():.3f}, std {d.std():.3f} DN")


def main():
    if "--karanlik" in sys.argv:
        return dark_map(sys.argv[sys.argv.index("--karanlik") + 1])
    png = Path(sys.argv[sys.argv.index("--png") + 1]) if "--png" in sys.argv else None
    out = {}
    print(f"{'':10}{'isaret':>8}{'p1':>8}{'p99':>8}{'gurultu':>9}{'titreme':>9}{'degisen':>9}  en benzer")
    for d in sorted((HOME / "ham").iterdir()):
        for name in ("gece66", "gece33", "ref"):
            p = d / f"{name}.npz"
            if not p.exists() or name == "gece33":
                continue
            r = look(p)
            like = max(((corr(r["ort"], v), k) for k, v in out.items()), default=(0, "-"))
            out[d.name] = r["ort"]
            print(f"{d.name} {name:6}{r['isaret']:8.2f}{r['p1']:8.2f}{r['p99']:8.2f}{r['gurultu']:9.2f}{r['titreme']:9.3f}"
                  f"{r['degisen']:9.1%}  {like[1]} {like[0]:.2f}", flush=True)
    np.savez(HOME / "ham" / "ozet.npz", **out)
    if png:
        from PIL import Image, ImageDraw
        ims = []
        for k, m in out.items():
            lo, hi = np.percentile(m, [1, 98])
            im = Image.fromarray(np.uint8(np.clip((m - lo) / max(hi - lo, 0.3), 0, 1) ** 0.6 * 255))
            ImageDraw.Draw(im).text((6, 4), k, fill=255)
            ims.append(np.asarray(im))
        ims += [np.zeros((240, 240), np.uint8)] * (-len(ims) % 6)
        Image.fromarray(np.vstack([np.hstack(ims[i:i + 6]) for i in range(0, len(ims), 6)])).save(png)


if __name__ == "__main__":
    main()
