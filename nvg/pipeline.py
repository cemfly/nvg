"""Saf numpy goruntu isleme hatti: kamera ve ekrandan bagimsiz, PC'de test edilebilir.

Kare akisi (Processor.process):
  Y (uint8) -> satir duzeltme -> hizli EMA (0.5) + yavas EMA (0.8) -> [YZ ya da klasik derin mod]
  -> germe -> LUT indeksi
YZ egitimi de row_fix / norm_params / noise_sigma / make_input fonksiyonlarini buradan kullanir;
calisma aniyla egitim arasindaki fark boylece sifir kalir.
"""
import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

W = H = 240
LUT_SCALE = 16                 # birikim 1/16 seviye hassasiyetle LUT'a girer
LUT_N = 256 * LUT_SCALE        # 4096 girisli LUT
ALPHA = 0.5                    # hizli EMA: acc = ALPHA*acc + (1-ALPHA)*y  (normal mod; YZ girdisi)
ALPHA_SLOW = 0.8               # yavas EMA (~9 kare): duragan bolgede daha temiz (derin mod; YZ girdisi)
INPUT_CLIP = (-1.0, 4.0)       # YZ girdisi normalize araligi (parlak lamba vb. icin kirpma)
# EMA'larin duragan sahnede tek kare gurultusune orani: sqrt((1-a)/(1+a))
SIG_FAST = ((1 - ALPHA) / (1 + ALPHA)) ** 0.5             # 0.577
SIG_SLOW = ((1 - ALPHA_SLOW) / (1 + ALPHA_SLOW)) ** 0.5   # 0.333
# YZ'nin uzamsal duzeltmesi, karisimin beklenen gurultusunun en fazla bu kati olabilir:
# gurultu boyundaki sapmalari temizler, gurultuden belirgin buyuk yapiyi (kucuk hedef) silemez,
# gurultuden buyuk yapi da uyduramaz (8 Ara 2026: sinirsiz modelde kucuk hedef korumasi %18-48'di)
R_CLIP = 2.0


def circle_mask(h=H, w=W):
    """yuvarlak ekranda gorunen pikseller"""
    yy, xx = np.mgrid[:h, :w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = min(h, w) / 2.0
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def row_fix(y, k=11):
    """yatay cizgi gurultusu: her satirin ortalamasini komsu k satirin medyanina ceker.
    Satir kaymalari her karede degisir; medyan suzgec gercek yatay kenarlari korur.
    (Satir medyani tam sayi ciktigi icin 0.3 seviyelik kaymayi goremez; ortalama kullanilir.)"""
    rm = y.mean(axis=1, dtype=np.float32)
    trend = np.median(sliding_window_view(np.pad(rm, k // 2, mode="edge"), k), axis=1)
    return (y - (rm - trend)[:, None]).astype(np.float32, copy=False)


def box_blur(y, n):
    """n x n kutu ortalamasi, ayni boyutta (kenarlar tekrarlanir)"""
    if n <= 1:
        return y
    h, w = y.shape
    p = np.pad(y, n // 2, mode="edge")
    rows = sum(p[:, i:i + w] for i in range(n))
    return (sum(rows[i:i + h] for i in range(n)) / (n * n)).astype(np.float32, copy=False)


def norm_params(acc):
    """YZ girdisi icin siyah noktasi ve olcek: b = p1, s = 1 / (p99.5 - p1) (en az 1 seviye)"""
    lo, hi = np.percentile(acc[::2, ::2], [1.0, 99.5])
    return float(lo), 1.0 / max(float(hi - lo), 1.0)


def noise_sigma(cur, acc_prev, alpha=ALPHA, default=0.6):
    """karenin gurultu std'si (Y seviyesi): (cur - onceki EMA) farkinin MAD'inden.
    Duragan bolgede Var(fark) = s^2 * (1 + (1-a)/(1+a)); hareketli bolgeler medyanla elenir."""
    if acc_prev is None:
        return default
    d = (cur[::2, ::2] - acc_prev[::2, ::2]).ravel()
    mad = np.median(np.abs(d - np.median(d)))
    return float(1.4826 * mad / np.sqrt(1.0 + (1.0 - alpha) / (1.0 + alpha)))


def make_input(cur, acc, acc_slow, b, s, sigma):
    """YZ girdisi (1, 4, H, W): o anki kare, hizli EMA, yavas EMA, gurultu haritasi;
    normalize ve kirpilmis"""
    x = np.empty((1, 4) + cur.shape, np.float32)
    np.multiply(cur - b, s, out=x[0, 0])
    np.multiply(acc - b, s, out=x[0, 1])
    np.multiply(acc_slow - b, s, out=x[0, 2])
    x[0, 3].fill(sigma * s)
    np.clip(x, INPUT_CLIP[0], INPUT_CLIP[1], out=x)
    return x


def build_luts(gain=1.0, black=0.0, gamma=0.8, mode="green"):
    """LUT indeksi (Y*16) -> ekran icin RGB565 (big-endian) ve onizleme icin RGB888.
    Onizleme 565 degerlerinden geri acilir: ekrandaki tonlarin birebir aynisi."""
    yv = np.arange(LUT_N, dtype=np.float32) / LUT_SCALE
    v = (np.clip((yv - black) * gain, 0, 255) / 255.0) ** gamma
    if mode == "white":
        r = g = b = v
    else:                              # P43 benzeri sari-yesil
        r, g, b = v * 0.35, v, v * 0.10
    r5 = np.round(r * 31).astype(np.uint16)
    g6 = np.round(g * 63).astype(np.uint16)
    b5 = np.round(b * 31).astype(np.uint16)
    lut565 = ((r5 << 11) | (g6 << 5) | b5).astype(">u2")
    lut_rgb = np.stack([r5 * 255 // 31, g6 * 255 // 63, b5 * 255 // 31], axis=1).astype(np.uint8)
    return lut565, lut_rgb


class Processor:
    """Y karesini LCD icin LUT indeksine cevirir; EMA, germe ve mod durumu burada tutulur.

    Modlar:
      normal: hizli EMA (0.5)
      ai:     YZ gurultu temizleyici; sahne ai_on'dan fazla germe isteyince acilir, ai_off altinda kapanir
      deep:   klasik derin karanlik: yavas EMA'nin 3x3 ortalamasi; YZ yoksa max_gain ustunde acilir
    """

    def __init__(self, cfg, denoiser=None, log=print):
        self.cfg = cfg
        self.denoiser = denoiser
        self.log = log
        self.mask = circle_mask()
        self.acc = None                # satir duzeltilmis karelerin hizli EMA'si
        self.acc_slow = None           # ayni karelerin yavas EMA'si
        self.gain, self.black, self.need = 1.0, 0.0, 1.0
        self.mode = "normal"
        self.n = 0
        self.ai_ms = 0.0               # YZ adiminin kayan ortalama suresi
        self.ai_frames = 0
        self.ai_disabled = False
        self.lut565, self.lut_rgb = build_luts(1.0, 0.0, cfg.gamma, cfg.color)

    def process(self, y8):
        cfg = self.cfg
        y = y8.astype(np.float32)
        if cfg.row_fix and self.need > cfg.row_fix_gain:
            y = row_fix(y)
        sigma = noise_sigma(y, self.acc) if self.mode == "ai" else 0.0
        if self.acc is None:
            self.acc, self.acc_slow = y.copy(), y.copy()
        else:
            self.acc += (1.0 - ALPHA) * (y - self.acc)
            self.acc_slow += (1.0 - ALPHA_SLOW) * (y - self.acc_slow)

        if self.mode == "ai":
            out = self._denoise(y, sigma)
        elif self.mode == "deep":
            out = box_blur(self.acc_slow, cfg.deep_box)    # dogrusal: EMA(kutu(y)) = kutu(EMA(y))
        else:
            out = self.acc
        if out is None:                # YZ bu karede devre disi kaldi
            out = self.acc

        idx = np.clip(out * LUT_SCALE, 0, LUT_N - 1).astype(np.uint16)
        if cfg.auto_gain and self.n % 5 == 0:
            self._update_stretch(idx)
        self.n += 1
        return idx

    def _denoise(self, y, sigma):
        t0 = time.perf_counter()
        b, s = norm_params(self.acc)
        try:
            out_n = self.denoiser(make_input(y, self.acc, self.acc_slow, b, s, sigma))
        except Exception as e:         # model hatasi goruntuyu durdurmasin
            self._disable_ai(f"YZ hatasi: {e}")
            return None
        dt = (time.perf_counter() - t0) * 1000.0
        self.ai_ms = dt if self.ai_frames == 0 else 0.9 * self.ai_ms + 0.1 * dt
        self.ai_frames += 1
        if self.ai_frames >= 20 and self.ai_ms > self.cfg.ai_max_ms:
            self._disable_ai(f"YZ cok yavas ({self.ai_ms:.0f} ms > {self.cfg.ai_max_ms:.0f} ms)")
        return out_n / s + b

    def _disable_ai(self, reason):
        self.ai_disabled = True
        self.log(f"{reason}; klasik moda geciliyor")
        self._update_mode()

    def _update_stretch(self, idx):
        cfg = self.cfg
        v = idx[self.mask]             # sadece yuvarlak ekranda gorunen alan
        k_lo, k_hi = int(v.size * 0.01), int(v.size * 0.995)
        p = np.partition(v, (k_lo, k_hi))
        lo, hi = p[k_lo] / LUT_SCALE, p[k_hi] / LUT_SCALE
        self.need = 255.0 / max(hi - lo, 1.0)
        self._update_mode()
        cap = cfg.max_gain if self.mode == "normal" else cfg.deep_max_gain
        target = min(cap, max(1.0, self.need))
        self.gain += 0.3 * (target - self.gain)        # yumusak gecis, titreme olmasin
        self.black += 0.3 * (lo - self.black)
        self.lut565, self.lut_rgb = build_luts(self.gain, self.black, cfg.gamma, cfg.color)

    def _update_mode(self):
        c, need = self.cfg, self.need
        ai_ok = c.ai and self.denoiser is not None and not self.ai_disabled
        old = self.mode
        if ai_ok:
            if self.mode != "ai" and need > c.ai_on:
                self.mode = "ai"
            elif self.mode == "ai" and need < c.ai_off:
                self.mode = "normal"
            elif self.mode == "deep":
                self.mode = "ai" if need > c.ai_off else "normal"
        elif self.mode == "ai":
            self.mode = "deep" if (c.deep_dark and need > c.max_gain / 2) else "normal"
        elif self.mode == "normal" and c.deep_dark and need > c.max_gain:
            self.mode = "deep"
        elif self.mode == "deep" and need < c.max_gain / 2:
            self.mode = "normal"
        if self.mode != old:
            self.log(f"mod: {old} -> {self.mode} (gereken germe {need:.1f}x)")
