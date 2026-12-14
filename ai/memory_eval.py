"""Hafizali modelin sinavi: calisma ani kodu (nvg/memory.py, nvg/pipeline.py), egitimde kullanilmayan
gercek karanlik kaydi (.nvg-ai/gece/001: camasirlik, lux 0.1).

  python -m ai.memory_eval .nvg-ai/runs/hafiza_98 .nvg-ai/runs/hafiza_294 [--png cikti.png]
  ... --sahne 017        (.nvg-ai/ham/017 kaydinda; sinav sahneleri: EXAM, egitime girmez)
"""
import sys
from pathlib import Path

import numpy as np

from nvg import memory as M
from nvg import pipeline as pl
from nvg import raw
from nvg.config import Config

HOME = Path.home() / ".nvg-ai"
EXAM = ("014", "015", "016", "017", "018", "019")       # 14 Ara gezisi: gomlek ve pencere; egitimde kullanma
DEG = 240 / 43.0                                        # piksel / derece
MASK = pl.circle_mask()
MASK[:26] = MASK[-26:] = False
MASK[:, :26] = MASK[:, -26:] = False


def hp(a):
    a = np.float32(a)
    return a - pl.big_blur(a, 31)


def snr(x, ref):
    """ince ayrintida sinyal/gurultu gucu"""
    c = np.corrcoef(hp(x)[MASK], hp(ref)[MASK])[0, 1]
    return float(c * c / (1 - c * c)) if c > 0 else 0.0


def sd(s, c=1.0):
    """beklenen gurultu (DN); c: kisa pozlama telafisi"""
    return np.sqrt(M.SHOT * c * np.maximum(s, 0) + (M.READ * c) ** 2)


class Night:
    """gercek sahne (210 kare ortalamasi) + gercek, sahneyle kaymayan gurultu + benzetilmis bas donusu"""

    def __init__(self, scene=None):
        if scene:
            p = np.load(HOME / "ham" / scene / "gece66.npz")["planes"]
            r = np.stack([raw.planes_to_sums(x) for x in p]).astype(np.float32) / 36 - raw.DARK
        else:
            r = np.load(HOME / "gece" / "001.npz")["R"].astype(np.float32) / 36 - raw.DARK
        self.mean = r[120:].mean(axis=0)
        self.noise = r[:120] - self.mean
        # kayit sirasinda isigin yavas degismesi gurultu degildir; kisik isik sinavinda siyah leke gibi gorunur
        self.noise -= pl.big_blur(np.float32(self.noise.mean(axis=0)), 31)
        # foton gurultusu sahneye baglidir: birim gurultuye cevrilir, frame() o anki isiga gore olcekler
        # (yoksa parlak pencerenin gurultusu, kafa donunce karanligin ustunde asili kaliyordu)
        self.unit = np.clip(self.noise / sd(self.mean), -8, 8)
        self.noise = self.unit * sd(3.0)                   # duz karanlik sinavlarinin zemini
        self.big = np.pad(self.mean, 360, mode="reflect")

    def view(self, x):
        x = int(round(x))
        return self.big[360:600, 360 + x:600 + x]

    def frame(self, i, a, b, dim=1.0, short=False):
        """a -> b pozlama boyunca konum; short: 33 ms, telafi edilmis"""
        s = np.mean([self.view(x) for x in np.unique(np.round(np.linspace(a, b, 9)))], axis=0) * dim
        c = 2.0 if short else 1.0
        return s + self.unit[(i * 7) % len(self.unit)] * sd(s, c), self.view((a + b) / 2) * dim, c


def pan(t, v):
    """1.5 sn dur, sonra v derece/sn ile saga sola"""
    q = max(0.0, t - 1.5) * v * DEG % 500
    return q if q < 250 else 500 - q


def classic(mode, denoiser=None):
    """bugunku hat: 'deep' ya da 'ai' (4 bin parametre); Y esdegeri girer, DN doner"""
    p = pl.Processor(Config(ai=mode == "ai", local_contrast=False, dither=False), denoiser, log=lambda *_: None)
    p.mode = mode
    p._update_mode = lambda: None

    def step(s, c):
        y = raw.to_y(np.maximum(np.rint((s + raw.DARK) * 36), 0).astype(np.uint32))
        return np.float32(p.process(y)) / pl.LUT_SCALE
    return step


def memory(core):
    d, tr = M.MemoryDenoiser(core), M.Tracker()

    def step(s, c):
        s = pl.row_fix(np.float32(s))
        cur = np.float32(M.vst(s, c))
        shift = (0, 0) if d.mem is None else tr.find(d.mem if c == d.c else np.float32(M.vst(M.unvst(d.mem, d.c), c)), cur)
        return d.step(s, shift, c)
    return step


def run(night, make, v, fps=15, short=False, dim=1.0, sec=6.0, target=None):
    """doner: (medyan snr, son goruntu, son gercek)"""
    step, t, i, got = make(), 0.0, 0, []
    while t < sec:
        s, ref, c = night.frame(i, pan(t, v), pan(t + (0.033 if short else 0.066), v), dim, short)
        out = step(s, c)
        if t > 2:
            got.append(snr(out, ref))
        t, i = t + 1 / fps, i + 1
    return float(np.median(got)), out, ref


def small_targets(night, make, levels=(1, 2, 3, 5), n=40, frames=30):
    """duz karanlikta 3x6 piksel hedef: korunan kontrast orani (1 = tam)"""
    rng, res = np.random.default_rng(0), {}
    for k in levels:
        a = make(), make()                              # ayni gurultu, hedefli ve hedefsiz: fark = hedefin kalani
        yx = [(int(y), int(x)) for y, x in rng.integers(40, 190, (n, 2))]
        add = np.zeros((240, 240), np.float32)
        for y, x in yx:
            add[y:y + 6, x:x + 3] = k * M.READ
        for i in range(frames):
            o = [f(3.0 + night.noise[i] + g, 1.0) for f, g in zip(a, (add, 0 * add))]
        on = add > 0
        res[k] = float((o[0] - o[1])[on].mean() / (k * M.READ))
    return res


def hallucination(night, make, frames=40):
    """dumduz sahne: goruntude kalan dusuk frekansli leke (gercek gurultunun kati olarak)"""
    f = make()
    for i in range(frames):
        o = f(3.0 + night.noise[i], 1.0)
    return float(pl.box_blur(hp(o), 7)[MASK].std())


def torch_core(path):
    import torch

    from ai import memory_model as T
    ck = torch.load(path, map_location="cpu")
    core = T.Core(*T.SIZES[ck["size"]]).eval()
    core.load_state_dict(ck["core"])
    torch.set_grad_enabled(False)
    return (lambda x: core(torch.from_numpy(x)).numpy()), ck["step"]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    png = scene = None
    if "--sahne" in sys.argv:
        scene = sys.argv[sys.argv.index("--sahne") + 1]
        args.remove(scene)
    if "--png" in sys.argv:
        png = Path(sys.argv[sys.argv.index("--png") + 1])
        args = [a for a in args if a != str(sys.argv[sys.argv.index("--png") + 1])]
    from nvg.ai import load_denoiser
    old = load_denoiser(Path("models/nvg_denoise.onnx"), Path("models/nvg_denoise.npz"), 4, log=lambda *_: None)
    slope = 219 / np.log1p((raw.WHITE - raw.BLACK) / raw.KNEE) / raw.KNEE      # Y / DN, karanlikta
    in_dn = lambda f: (lambda: (lambda g: lambda s, c: g(s, c) / slope)(f()))  # noqa: E731
    models = {"derin": in_dn(lambda: classic("deep")), "eski YZ": in_dn(lambda: classic("ai", old))}
    for a in args:
        a = Path(a) if a.endswith(".pt") else Path(a) / "best.pt"       # klasor (best.pt) ya da dosya (last.pt)
        core, step = torch_core(a)
        models[f"{a.parent.name}@{step}"] = lambda core=core: memory(core)
    night, rows = Night(scene), []
    cases = [("dur", 0, 15, False, 1), ("5 d/s", 5, 15, False, 1), ("15 d/s", 15, 20, True, 1), ("30 d/s", 30, 20, True, 1),
             ("dur, isik 1/4", 0, 15, False, .25), ("5 d/s, 1/4", 5, 15, False, .25), ("15 d/s, 1/4", 15, 20, True, .25)]
    print("ince ayrinti sinyal/gurultu gucu (medyan)\n" + " " * 18 + "".join(f"{c[0]:>15}" for c in cases))
    for name, make in models.items():
        r = [run(night, make, v, fps, sh, dim) for _, v, fps, sh, dim in cases]
        rows.append([x[1] for x in r] + [r[0][2]])
        print(f"{name:18}" + "".join(f"{x[0]:15.2f}" for x in r), flush=True)
    for name, make in models.items():
        print(f"{name:18} kucuk hedef", {k: round(v, 2) for k, v in small_targets(night, make).items()},
              "| duz sahnede leke %.3f DN" % hallucination(night, make), flush=True)
    if png:
        from PIL import Image
        gray = lambda a, hi: np.uint8(np.clip((a - np.percentile(a, 1)) / hi, 0, 1) ** 0.7 * 255)      # noqa: E731
        cols = (0, 2, 4)                                 # dur, 15 d/s, 1/4 isik
        his = [np.ptp(np.percentile(rows[-1][j], [1, 99.3])) for j in cols]
        Image.fromarray(np.concatenate([np.concatenate([gray(r[j], h) for j, h in zip(cols, his)], 1) for r in rows], 0)).save(png)


if __name__ == "__main__":
    main()
