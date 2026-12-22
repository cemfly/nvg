"""Temiz goruntu (ortak isik birimi) -> ekran degeri 0..255. Golge modu, yerel kontrast ve germenin yerine gecer.

1) logaritmik olcek: L = ln(1 + s/KNEE)
2) kenar koruyan taban (hizli yonlendirilmis suzgec): isigin cevresinde siyah hale olusmaz
3) tabana tek ton egrisi. Her parlaklik diliminin egimi, gurultunun ustunde ayrinti tasiyan piksel payina gore
   (Eilertsen, Mantiuk, Unger 2015, "Real-time noise-aware tone mapping", kapali cozum): lamba ile karanlik
   arasindaki bos dilimlere ekran harcanmaz. Dilimin en yuksek egimi, kalan gurultu ekranda gorunmeyecek kadar
4) ayrinti: gurultunun ustundekiler guclenir, gurultu boyundakiler buyutulmez
Egri zamanda yumusatilir: isik girip cikinca goruntu atlamaz.
"""
import numpy as np

from nvg.pipeline import LUT_N, LUT_SCALE, _lerp_up, box_blur, build_dither, circle_mask

KNEE = 2.0                     # DN: altinda dogrusal, ustunde logaritmik
BINS = 32
RADIUS, EPS = 11, 0.06         # taban: ceyrek cozunurlukte pencere; bundan kucuk L oynamasi ayrinti sayilir
LOW, HIGH = 0.15, 0.90         # egrinin kullandigi ekran araligi (LOW: karanlik yerlerin tabani, ayar: core_floor)
GAIN = 0.80                    # en yuksek egim (ekran / L)
NOISE_SHOWN = 0.022            # ekranda izin verilen gurultu (std; 1/63 = bir yesil basamak)
SIGMA_NOM, SPATIAL = 0.13, 0.7 # duragan hafizanin gurultusu (VST) ve uzamsal temizlikten sonra kalan pay
MID = 0.14                     # los sahnede orta parlaklik en az LOW + MID'e kaldirilir
DETAIL, CORE = 1.5, 3.0        # ayrinti carpani; bu kadar gurultu katinin altindaki ayrinti guclenmez
FLOOR = 0.12                   # duz alanlarin egrideki payi
RATE, FAST, SNAP = 0.17, 0.5, 0.85 # egrinin kare basina uyumu; buyuk degisimde hizli, ani isikta (core.light_jump) hemen


def small(a):
    return a.reshape(a.shape[0] // 4, 4, a.shape[1] // 4, 4).mean(axis=(1, 3), dtype=np.float32)


def large(a, n=240):
    return _lerp_up(_lerp_up(np.float32(a), n).T, n).T


def base_layer(L):
    """(taban, ceyrek cozunurlukte yerel ortalama, yerel degisinti)"""
    q = small(L)
    m = box_blur(q, RADIUS)
    v = np.maximum(box_blur(q * q, RADIUS) - m * m, 0)
    a = v / (v + EPS)
    b = m * (1 - a)
    return large(box_blur(a, RADIUS)) * L + large(box_blur(b, RADIUS)), q, v


def curve(p, cap, step, room):
    """egimler: p'ye gore agirlikli en az kontrast kaybi; 0 <= s <= cap, toplam(s)*step <= room"""
    s = cap.copy()
    if s.sum() * step <= room:
        return s
    p = p / p.sum() + 1e-6
    on = np.ones(len(p), bool)
    for _ in range(len(p)):
        mu = (cap[on].sum() - room / step) / (1 / p[on]).sum()
        s = np.where(on, cap - mu / p, 0.0)
        if s.min() >= -1e-9:
            break
        on &= s > 0
    return np.maximum(s, 0.0)


def dither():
    """bir yesil basamak genliginde Bayer deseni (0..255 olceginde)"""
    return np.ascontiguousarray(build_dither() * (255.0 / 63.0), np.float32)


class Tone:
    def __init__(self, detail=DETAIL, low=LOW):
        self.detail, self.low = detail, low
        self.mask = small(np.float32(circle_mask())) > 0.99
        self.lo, self.hi, self.node = 0.0, 1.0, None       # egri: [lo, hi] araliginda BINS+1 dugum
        self.light = 0.0                                   # sahnenin orta parlakligi (DN)
        self.snap = False                                  # bu karede isik aniden degisti

    def noise(self, s, k, r, sigma):
        """L biriminde kalan gurultu"""
        s = np.maximum(s, 0)
        return SPATIAL * sigma * np.sqrt(k * s + r * r) / (KNEE + s)

    def adapt(self, q, v, k, r):
        """egriyi bu kareye gore yenile (kare basina bir kez, 60x60 veriyle)"""
        x, c = q[self.mask], np.sqrt(v[self.mask])
        lo, hi = np.percentile(x, (0.5, 99.8))
        hi = max(hi, lo + 0.25)
        step = (hi - lo) / BINS
        mid = lo + step * (np.arange(BINS) + 0.5)
        n = self.noise(KNEE * np.expm1(mid), k, r, SIGMA_NOM)
        cap = np.minimum(GAIN, NOISE_SHOWN / n)
        i = np.clip(((x - lo) / step).astype(int), 0, BINS - 1)
        w = np.where(c > 1.5 * n[i], np.minimum(c, 1.0), 0.0)            # gurultunun ustunde ayrinti var mi
        p = np.bincount(i, w, BINS)
        p = (1 - FLOOR) * p / max(p.sum(), 1e-6) + FLOOR * np.bincount(i, None, BINS) / len(x)
        node = np.concatenate([[0.0], np.cumsum(curve(p, cap, step, HIGH - self.low)) * step])
        center = float(np.median(x))
        self.light = KNEE * float(np.expm1(center))
        med = np.interp(center, lo + step * np.arange(BINS + 1), node)
        node = node + self.low + min(max(0.0, MID - med), HIGH - self.low - node[-1])
        if self.node is None:
            self.lo, self.hi, self.node = lo, hi, node
            return
        grid = np.linspace(min(lo, self.lo), max(hi, self.hi), BINS + 1)  # iki egri ortak izgarada harmanlanir
        old = np.interp(grid, np.linspace(self.lo, self.hi, BINS + 1), self.node)
        new = np.interp(grid, np.linspace(lo, hi, BINS + 1), node)
        rate = SNAP if self.snap else FAST if np.abs(new - old).max() > 0.3 else RATE
        self.node = old + rate * (new - old)
        shrink = RATE * 0.5                                               # izgara yavasca daralir
        a, b = grid[0] + shrink * (lo - grid[0]), grid[-1] + shrink * (hi - grid[-1])
        self.node = np.interp(np.linspace(a, b, BINS + 1), grid, self.node)
        self.lo, self.hi = a, b

    def __call__(self, s, k, r, sigma):
        """s: temiz goruntu, sigma: VST biriminde gurultu haritasi -> float32 0..255"""
        L = np.float32(np.log1p(np.maximum(s, -0.6 * KNEE) / KNEE))
        B, q, v = base_layer(L)
        self.adapt(q, v, k, r)
        x = np.clip((B - self.lo) / (self.hi - self.lo) * BINS, 0, BINS - 1e-3)
        i = x.astype(np.int32)
        n0 = np.float32(self.node)
        d, t = L - B, CORE * self.noise(s, k, r, sigma)
        g = np.minimum(GAIN, NOISE_SHOWN / self.noise(s, k, r, SIGMA_NOM))
        d2 = d * d
        b = n0[i] + (x - i) * (n0[i + 1] - n0[i])
        d = d * g * (1 + (self.detail - 1) * d2 / (d2 + t * t))
        room = np.maximum(np.where(d < 0, b, 1 - b), 1e-3)
        out = b + d / np.sqrt(1 + (d / room) ** 2)       # siyaha ya da tam yesile kesilmez, uca dogru sikisir
        return np.float32(255 * np.clip(out, 0, 1))

    def index(self, s, k, r, sigma, dith):
        """ekran LUT'unun indeksi (0..4095)"""
        return np.clip((self(s, k, r, sigma) + dith) * LUT_SCALE, 0, LUT_N - 1).astype(np.uint16)
