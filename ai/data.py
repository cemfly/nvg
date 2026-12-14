"""Egitim verisi (numpy, torch'suz): temiz goruntu + gurultu + kafa hareketi -> (girdi, hedef).

Satir duzeltme, EMA, normalizasyon ve gurultu tahmini calisma anindakiyle ayni: nvg.pipeline.

Gurultu modeli (8 Ara 2026 Pi 4 olcumleri, 66 ms / 21.8x, 240x240 Y):
  beyaz zamansal gurultu 0.47-0.79 Y seviyesi, satir gurultusu ~0.33 (her karede degisir),
  sabit desen ihmal edilebilir; isik arttikca sinyale bagli terim. Burada rastgele araliklarla
  genisletildi: beyaz 0.35-1.0, satir 0.05-0.4, sinyal terimi 0-0.06, komsu korelasyonu 0-0.5.
"""
from pathlib import Path

import numpy as np

from nvg import pipeline as pl

K = 10                         # dizideki kare sayisi (yavas EMA 0.8 bunda oturur: ilk kare payi %13)
DEEP_BOX = 3                   # klasik derin mod = yavas EMA'nin 3x3 ortalamasi (karsilastirma icin)
ALIGN = True                   # Config.align ile ayni olmali: ortalamalar her karede hizalanir


# ---------------------------------------------------------------- temiz goruntuler

def _gauss_blur(img, sigma):
    if sigma <= 0.05:
        return img
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    p = np.pad(img, r, mode="reflect")
    t = sum(k[i] * p[:, i:i + img.shape[1]] for i in range(2 * r + 1))
    return sum(k[i] * t[i:i + img.shape[0]] for i in range(2 * r + 1)).astype(np.float32)


def dead_leaves(rng, size=320, n=2500, rmin=1.5, rmax=110.0):
    """olu yapraklar modeli: ust uste binen daire ve dikdortgenler, r^-3 boyut dagilimi;
    dogal goruntulerin olcekten bagimsiz kenar istatistigine yakin. Oda sahnesi icin
    dikdortgen (esya kenari), doku ve aydinlatma egimi de eklenir."""
    img = np.full((size, size), rng.uniform(0.1, 0.9), np.float32)
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    u = rng.random(n)
    radii = 1.0 / np.sqrt(rmin ** -2 - u * (rmin ** -2 - rmax ** -2))
    for r in radii:
        cy, cx = rng.uniform(-r, size + r, 2)
        y0, y1 = max(0, int(cy - r)), min(size, int(cy + r) + 1)
        x0, x1 = max(0, int(cx - r)), min(size, int(cx + r) + 1)
        if y0 >= y1 or x0 >= x1:
            continue
        sy, sx = yy[y0:y1, x0:x1], xx[y0:y1, x0:x1]
        if rng.random() < 0.4:                          # dikdortgen
            ar = rng.uniform(0.3, 3.0)
            m = (np.abs(sy - cy) <= r * np.sqrt(ar)) & (np.abs(sx - cx) <= r / np.sqrt(ar))
        else:
            m = (sy - cy) ** 2 + (sx - cx) ** 2 <= r * r
        val = rng.beta(1.3, 1.3)
        if r > 6 and rng.random() < 0.3:                # doku ya da egim
            g = rng.normal(0, 1, 2) * rng.uniform(0, 0.004)
            val = val + g[0] * (sy - cy) + g[1] * (sx - cx) + rng.normal(0, rng.uniform(0, 0.06), sy.shape)
        img[y0:y1, x0:x1][m] = val[m] if np.ndim(val) else val
    img = _gauss_blur(np.clip(img, 0, 1), rng.uniform(0.3, 1.3))
    # aydinlatma: lamba egimi ve lens vinyetlemesi
    c = (size - 1) / 2
    rad2 = ((yy - c) ** 2 + (xx - c) ** 2) / (c * c)
    light = (1 - rng.uniform(0, 0.6) * rad2) * (1 + rng.uniform(-0.5, 0.5) * (yy - c) / c)
    img = img * np.clip(light, 0.05, None)
    img -= img.min()
    return (img / max(img.max(), 1e-6)).astype(np.float32)


# egitim ve dogrulama/degerlendirme ayni dogal goruntuyu paylasmasin (8 Ara incelemesi)
SKIMAGE_TRAIN = ("coffee", "chelsea", "coins", "moon", "page", "text", "rocket",
                 "hubble_deep_field", "immunohistochemistry", "brick", "grass")
SKIMAGE_VAL = ("camera", "astronaut", "gravel")


def skimage_images(names=SKIMAGE_TRAIN):
    """scikit-image ile gelen dogal goruntuler (indirme gerektirmeyenler), gri, 0-1"""
    try:
        from skimage import data, color, transform
    except ImportError:
        return []
    out = []
    for name in names:
        try:
            im = getattr(data, name)()
        except Exception:
            continue
        im = np.asarray(im, np.float32)
        if im.ndim == 3:
            im = color.rgb2gray(im[..., :3] / (255.0 if im.max() > 1 else 1.0))
        elif im.max() > 1:
            im = im / 255.0
        for scale in (1.0, 0.6):
            s = transform.rescale(im, scale, anti_aliasing=True) if scale != 1.0 else im
            if min(s.shape) >= 200:
                out.append(np.ascontiguousarray(s, np.float32))
    return out


def build_bank(seed, n_dead=300, size=320, skimage_set="train"):
    """skimage_set: "train" (egitim), "val" (dogrulama/degerlendirme) ya da None"""
    rng = np.random.default_rng(seed)
    bank = [dead_leaves(rng, size) for _ in range(n_dead)]
    if skimage_set:
        bank += skimage_images(SKIMAGE_TRAIN if skimage_set == "train" else SKIMAGE_VAL)
    return bank


# ---------------------------------------------------------------- diziler ve ornekler

def make_sample(noisy_frames, clean_last):
    """calisma anindaki adimlar: satir duzeltme -> hizli/yavas EMA -> gurultu tahmini -> girdi.
    Doner: x (4,h,w), hedef (1,h,w), klasik derin mod (1,h,w); hepsi ayni normalizasyonda."""
    acc = acc_prev = slow = None
    for y in noisy_frames:
        y = pl.row_fix(y)
        if acc is None:
            acc, slow = y.copy(), y.copy()
        else:
            if ALIGN:                                  # calisma anindaki hizalamanin aynisi
                d = pl.estimate_shift(acc, y)
                acc, slow = pl.shift_fill(acc, *d, y), pl.shift_fill(slow, *d, y)
            acc_prev = acc.copy()
            acc += (1.0 - pl.ALPHA) * (y - acc)
            slow += (1.0 - pl.ALPHA_SLOW) * (y - slow)
    sigma = pl.noise_sigma(y, acc_prev)
    b, s = pl.norm_params(acc)
    x = pl.make_input(y, acc, slow, b, s, sigma)[0]
    lo, hi = pl.INPUT_CLIP
    tgt = np.clip((clean_last - b) * s, lo, hi)[None].astype(np.float32)
    deep_n = np.clip((pl.box_blur(slow, DEEP_BOX) - b) * s, lo, hi)[None].astype(np.float32)
    return x, tgt, deep_n


def _positions(rng, n_avail, size, v):
    span = [t * v for t in range(K)]
    lo = max(0.0, -min(span))
    hi = n_avail - size - max(0.0, max(span))
    start = rng.uniform(lo, max(lo, hi))
    return [int(round(start + d)) for d in span]


def add_small_targets(img, rng, amp, sw, ys, xs, size):
    """uzaktaki insan/hayvan gibi kucuk, sonuk hedefler (1-6 piksel, 0.5-4 gurultu kati):
    model bunlari gurultu sanip silmemeyi ogrensin. Hedefler son karenin kirpma penceresine
    konur (ys/xs: karelerin kirpma konumlari); gorunmeyen yere konan hedef egitime girmez."""
    img = img.copy()
    y_lo, x_lo = ys[-1], xs[-1]
    for _ in range(rng.integers(1, 9)):
        h, w = rng.integers(1, 7, 2)
        y0 = y_lo + rng.integers(0, size - h)
        x0 = x_lo + rng.integers(0, size - w)
        img[y0:y0 + h, x0:x0 + w] += rng.choice((-1.0, 1.0)) * rng.uniform(0.5, 4.0) * sw / amp
    return img


def synth_sequence(img, rng, size=128, amp=None, static=None, sigma_w=None, targets=None):
    """temiz banka goruntusunden K karelik gurultulu dizi (Y seviyesi) ve son karenin temiz hali"""
    hh, ww = img.shape
    static = rng.random() < 0.35 if static is None else static
    v = np.zeros(2) if static else rng.uniform(-4, 4, 2)
    ys = _positions(rng, hh, size, v[0])
    xs = _positions(rng, ww, size, v[1])
    if amp is None:                                    # %15 neredeyse sinyalsiz: model sekil uydurmasin
        amp = rng.uniform(0.01, 0.5) if rng.random() < 0.15 else float(np.exp(rng.uniform(np.log(0.7), np.log(60))))
    black = 16.0 + rng.uniform(-0.3, 1.5)
    sw = rng.uniform(0.35, 1.0) if sigma_w is None else sigma_w
    if targets if targets is not None else rng.random() < 0.6:
        img = add_small_targets(img, rng, amp, sw, ys, xs, size)
    sr, k_shot, rho = rng.uniform(0.05, 0.4), rng.uniform(0, 0.06), rng.uniform(0, 0.5)
    obj = None
    if not static and rng.random() < 0.3:              # kendi hareket eden nesne
        obj = (rng.uniform(0, size, 2), rng.uniform(-5, 5, 2), rng.uniform(6, 24), rng.uniform(0, 1))
    gy, gx = np.mgrid[:size, :size].astype(np.float32)
    frames, clean = [], None
    for t in range(K):
        c = img[ys[t]:ys[t] + size, xs[t]:xs[t] + size].copy()
        if obj is not None:
            p0, vel, r, g = obj
            cy, cx = p0 + t * vel
            c[(gy - cy) ** 2 + (gx - cx) ** 2 <= r * r] = g
        clean = black + amp * c
        white = rng.normal(0, 1, (size, size)).astype(np.float32)
        corr = pl.box_blur(rng.normal(0, 1, (size, size)).astype(np.float32), 3) * 3.0
        n = np.sqrt(sw ** 2 + k_shot * np.maximum(clean - black, 0)) * (np.sqrt(1 - rho ** 2) * white + rho * corr)
        n += sr * rng.normal(0, 1, (size, 1)).astype(np.float32)
        frames.append(np.clip(np.round(clean + n), 0, 255).astype(np.float32))
    return frames, clean.astype(np.float32)


def real_sequence(stack, clean, rng, size=160, static=None):
    """Pi'den gelen gercek yigin: ardisik K kare (gercek gurultu) + yigin ortalamasi (temiz).
    Kafa hareketi, gurultulu ve temiz karelerin birlikte kaydirilmasiyla benzetilir."""
    n, hh, ww = stack.shape
    i0 = rng.integers(0, n - K + 1)
    static = rng.random() < 0.35 if static is None else static
    v = np.zeros(2) if static else rng.uniform(-4, 4, 2)
    ys = _positions(rng, hh, size, v[0])
    xs = _positions(rng, ww, size, v[1])
    frames = [stack[i0 + t, ys[t]:ys[t] + size, xs[t]:xs[t] + size].astype(np.float32) for t in range(K)]
    return frames, clean[ys[-1]:ys[-1] + size, xs[-1]:xs[-1] + size].astype(np.float32)


def augment(frames, clean, rng):
    """yatay/dikey cevirme (satir gurultusu yatay kaldigi icin 90 derece dondurme yok)"""
    if rng.random() < 0.5:
        frames, clean = [f[:, ::-1] for f in frames], clean[:, ::-1]
    if rng.random() < 0.5:
        frames, clean = [f[::-1] for f in frames], clean[::-1]
    return [np.ascontiguousarray(f) for f in frames], np.ascontiguousarray(clean)


QUADRANTS = ("sol_ust", "sag_ust", "sol_alt", "sag_alt")    # tools/veri_topla.py bolgeleri


def region_of(path):
    """'sag_alt_k64.npz' -> 'sag_alt'"""
    return Path(path).stem.rsplit("_", 1)[0]


def overlapping_regions(region):
    """ayni sahne icerigini paylasan bolgeler: tam kare dort ceyregi icerir"""
    if region == "tam":
        return QUADRANTS
    return ("tam",) if region in QUADRANTS else ()


def load_real_stacks(paths):
    """Pi'deki tools/veri_topla.py ciktisi (.npz: frames (N,240,240) uint8)"""
    out = []
    for p in paths:
        d = np.load(p)
        st = d["frames"]
        out.append((st, st.astype(np.float32).mean(axis=0), str(p)))
    return out
