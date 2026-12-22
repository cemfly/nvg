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
R_CLIP = 0.8   # 14 Ara 2026: 2.0 sonuk hedefin %62sini siliyordu; model yeniden egitilmeden kisildi


def circle_mask(h=H, w=W):
    """yuvarlak ekranda gorunen pikseller"""
    yy, xx = np.mgrid[:h, :w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = min(h, w) / 2.0
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def row_fix(y, k=11, blocks=12):
    """yatay cizgi gurultusu: her satirin kaymasini komsu k satirin medyanina gore bulup siler.
    Satir kaymalari her karede degisir; medyan suzgec gercek yatay kenarlari korur.
    (Satir medyani tam sayi ciktigi icin 0.3 seviyelik kaymayi goremez; ortalama kullanilir.)
    Kayma satirin her yerinde aynidir, sahne degildir: satir bloklara bolunur, uctaki bloklar atilir.
    Yoksa karanlikta kucuk bir isik butun satiri karartiyordu (14 Ara 2026, kayit 010: 20 DN).
    Olagan kaymalarin cok ustundeki de gurultu degil, boydan boya ince nesnedir: dokunulmaz."""
    h, w = y.shape
    bw = w // blocks
    m = y[:, :bw * blocks].reshape(h, blocks, bw).mean(axis=2, dtype=np.float32)
    win = sliding_window_view(np.pad(m, ((k // 2, k // 2), (0, 0)), mode="edge"), k, axis=0)
    cut = blocks // 4
    off = np.sort(m - np.median(win, axis=2), axis=1)[:, cut:blocks - cut].mean(axis=1)
    off[np.abs(off) > 6 * np.median(np.abs(off)) + 1e-3] = 0
    return (y - off[:, None]).astype(np.float32, copy=False)


def box_blur(y, n):
    """n x n kutu ortalamasi, ayni boyutta (kenarlar tekrarlanir)"""
    if n <= 1:
        return y
    h, w = y.shape
    if y.dtype.kind in "uib":                      # 8 bitte ara toplam tasar
        y = y.astype(np.float32)
    p = np.pad(y, n // 2, mode="edge")
    rows = sum(p[:, i:i + w] for i in range(n))
    return (sum(rows[i:i + h] for i in range(n)) / (n * n)).astype(np.float32, copy=False)


_HANN = {}


def _half(img):
    h, w = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2
    return 0.25 * (img[0:h:2, 0:w:2] + img[1:h:2, 0:w:2] + img[0:h:2, 1:w:2] + img[1:h:2, 1:w:2])


def _subpixel(c, p, n):
    """tepe komsularindan parabolik alt piksel duzeltmesi (-0.5..0.5)"""
    l, m, r = c[(p - 1) % n], c[p], c[(p + 1) % n]
    q = l - 2 * m + r
    return 0.0 if abs(q) < 1e-12 else float(np.clip(0.5 * (l - r) / q, -0.5, 0.5))


def find_shift(ref, cur, max_shift=20, min_z=8.0):
    """kuresel kayma (dy, dx), tam sayi piksel: cur(p) ~ ref(p - d). Faz korelasyonu: yarim
    cozunurluk (Pi'de ~5 kat hizli, gurultuyu de azaltir) + alt piksel tepe. Tepe zayifsa
    (z < min_z) ya da kayma max_shift'i asarsa None: emin olunmayan hizalama yapilmaz."""
    a, b = _half(ref), _half(cur)
    h, w = a.shape
    win = _HANN.get((h, w))
    if win is None:
        win = _HANN[(h, w)] = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    r = np.fft.rfft2((a - a.mean()) * win).conj() * np.fft.rfft2((b - b.mean()) * win)
    r = np.fft.irfft2(r / (np.abs(r) + 1e-9), s=(h, w))
    py, px = np.unravel_index(int(np.argmax(r)), r.shape)
    if (r[py, px] - r.mean()) / (r.std() + 1e-12) < min_z:
        return None
    dy = (py if py <= h // 2 else py - h) + _subpixel(r[:, px], py, h)
    dx = (px if px <= w // 2 else px - w) + _subpixel(r[py], px, w)
    dy, dx = int(round(2 * dy)), int(round(2 * dx))
    return None if max(abs(dy), abs(dx)) > max_shift else (dy, dx)


def estimate_shift(ref, cur, max_shift=20, min_z=8.0):
    """find_shift, emin degilse (0, 0)"""
    return find_shift(ref, cur, max_shift, min_z) or (0, 0)


class Motion:
    """bas hareketi: kayma hizindan (px/sn, kayan ortalama) hareketli/duragan karari.
    Emin olunmayan karede (None: cok hizli donus ya da zifiri karanlik) durum korunur."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.moving = False
        self.speed = 0.0
        self._calm = 0.0               # yavas kalinan sure (sn)
        self._since = float("inf")      # son hareketten beri gecen sure (sn)

    @property
    def short(self):
        """kisa pozlama isteniyor mu: hareket bittikten sonra motion_exp_hold sn daha surer"""
        return self.moving or self._since < self.cfg.motion_exp_hold

    def update(self, shift, dt):
        self._decide(shift, dt)
        self._since = 0.0 if self.moving else self._since + dt
        return self.moving

    def _decide(self, shift, dt):
        if shift is None:
            return
        self.speed += 0.5 * (float(np.hypot(*shift)) / max(dt, 1e-3) - self.speed)
        if self.speed > self.cfg.motion_on:
            self.moving, self._calm = True, 0.0
        elif self.speed < self.cfg.motion_off:
            self._calm += dt
            if self._calm >= self.cfg.motion_hold:
                self.moving = False
        else:
            self._calm = 0.0


def shift_fill(img, dy, dx, fill):
    """img'yi (dy, dx) kaydirir; goruse yeni giren kenar fill'den (o anki kare) alinir"""
    if dy == 0 and dx == 0:
        return img
    h, w = img.shape
    out = fill.astype(np.float32, copy=True)
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = img[ys, xs]
    return out


def _lerp_up(a, size):
    """1. eksende 4 kat dogrusal buyutme"""
    k = a.shape[0]
    x = np.clip((np.arange(size) + 0.5) / 4 - 0.5, 0, k - 1)
    i0 = np.minimum(x.astype(np.intp), k - 2)
    f = (x - i0).astype(np.float32)[:, None]
    lo = a[i0]
    return lo + f * (a[i0 + 1] - lo)


def big_blur(img, n):
    """genis kutu ortalamasi (~n x n): ceyrek cozunurlukte, kumulatif toplamla (Pi'de numpy'nin
    matris carpimi yavas, 14 Ara 2026: 51 ms; bu yol kullaniliyor)"""
    h, w = img.shape
    s = img.reshape(h // 4, 4, w).sum(axis=1).reshape(h // 4, w // 4, 4).sum(axis=2) / 16.0
    m = max(1, n // 4) | 1
    r = m // 2
    c = np.cumsum(np.pad(s, ((r + 1, r), (r, r)), mode="edge"), axis=0, dtype=np.float64)
    c = np.cumsum(np.pad(c[m:] - c[:-m], ((0, 0), (1, 0))), axis=1)
    s = ((c[:, m:] - c[:, :-m]) / (m * m)).astype(np.float32)
    return _lerp_up(_lerp_up(s, h).T, w).T


def local_contrast(img, detail=1.8, base=0.7, n=41):
    """yerel kontrast: buyuk olcekli aydinlik farkini (lamba, vinyet) base katina sikistirir,
    ayrintiyi detail katina cikarir. Gurultu boyundaki ayrinti buyutulmez (coring), yani karli
    goruntuyu daha karli yapmaz; gurultuden buyuk yapi (kucuk hedef dahil) one cikar."""
    b = big_blur(img, n)
    d = img - b
    hp = img[:-1:3, :-1:3] - img[1::3, 1::3]             # capraz komsu farki: std = 1.41 x gurultu
    t = 3.0 * 1.4826 * float(np.median(np.abs(hp))) / 1.414 + 1e-3   # 3 x kalan gurultu
    d2 = d * d
    m = float(b.mean())
    return m + base * (b - m) + d * (1.0 + (detail - 1.0) * d2 / (d2 + t * t))


def build_dither(h=H, w=W):
    """4x4 Bayer, -0.5..+0.5: ekranin 64 yesil basamagindaki bantlanmayi kirar"""
    m = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32)
    return np.tile((m + 0.5) / 16.0 - 0.5, (h // 4 + 1, w // 4 + 1))[:h, :w]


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
      memory: hafizali model (nvg/memory.py); acikken ai ve deep'in yerine gecer
      deep:   klasik derin karanlik: yavas EMA'nin 3x3 ortalamasi; YZ yoksa max_gain ustunde acilir
    """

    def __init__(self, cfg, denoiser=None, log=print, memory=None, threaded=False):
        """memory: nvg.memory.MemoryDenoiser; threaded: model ayri is parcaciginda (canli kullanim)"""
        self.memory = memory if cfg.memory else None
        self.threaded, self.worker, self.tracker = threaded, None, None
        self.cfg = cfg
        self.denoiser = denoiser
        self.log = log
        self.mask = circle_mask()
        self.dither = build_dither() if cfg.dither else None
        self.acc = None                # satir duzeltilmis karelerin hizli EMA'si
        self.acc_slow = None           # ayni karelerin yavas EMA'si
        self.shift = (0, 0)            # son karede bulunan kuresel kayma
        self.motion = Motion(cfg)
        self.gain, self.black, self.need = 1.0, 0.0, 1.0
        self.mode = "normal"
        self.n = 0
        self.ai_ms = 0.0               # YZ adiminin kayan ortalama suresi
        self.ai_frames = 0
        self.ai_disabled = False
        self.lut565, self.lut_rgb = build_luts(1.0, 0.0, cfg.gamma, cfg.color)
        self.dark = None               # sabit desen; yalniz hafizali modda
        if memory is not None:
            from nvg.raw import load_dark
            self.dark = load_dark(cfg.path(cfg.dark_map), cfg.hflip, cfg.vflip, log)

    def process(self, y8, dt=1 / 15, scale=1.0):
        """dt: onceki kareden beri gecen sure (sn), hareket hizi icin; scale: kisa pozlama telafisi"""
        cfg = self.cfg
        out = self._remember(y8, dt, scale) if self.mode == "memory" else None
        if out is None:
            out = self._classic(y8, dt)
        return self._finish(out)

    def _remember(self, y, dt, scale):
        """hafizali model; hata olursa None doner ve klasik modlara gecilir"""
        from nvg import raw
        from nvg.memory import _track
        t0, m = time.perf_counter(), self.memory
        try:
            s = raw.from_tone(y.astype(np.float32)).astype(np.float32)
            if self.dark is not None:
                s -= scale * self.dark
            s = row_fix(s)
            if self.worker is not None:
                out = self.worker.show(s, dt, scale)
            else:
                shift = _track(self.tracker, m, s, scale) if self.cfg.align else (0, 0)
                if self.cfg.motion:
                    self.motion.update(shift, dt)
                out = m.step(s, shift, scale)
            out = raw.tone(out).astype(np.float32)
        except Exception as e:
            self.log(f"hafizali model kapandi: {e}")
            self.memory = None
            self._stop_worker()
            self._update_mode()
            return None
        self.acc, self.acc_slow = out.copy(), out.copy()     # klasik moda donulurse kaldigi yerden
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.ai_ms = 0.9 * self.ai_ms + 0.1 * dt_ms if self.ai_ms else dt_ms
        return out

    @property
    def short(self):
        return self.motion.short

    def _stop_worker(self):
        if self.worker is not None:
            self.worker.close()
            self.worker = None

    def close(self):
        self._stop_worker()

    def _classic(self, y8, dt):
        cfg = self.cfg
        y = y8.astype(np.float32)
        if cfg.row_fix and self.need > cfg.row_fix_gain:
            y = row_fix(y)
        if cfg.align and self.acc is not None:      # bas hareketi: eski ortalamalari yeni kareye hizala
            found = find_shift(self.acc, y, cfg.align_max)
            self.shift = found or (0, 0)
            was = self.motion.moving
            if cfg.motion and self.motion.update(found, dt) != was:
                self._update_mode()
            self.acc = shift_fill(self.acc, *self.shift, y)
            self.acc_slow = shift_fill(self.acc_slow, *self.shift, y)
            if found is None and self.motion.moving:     # hizli donus: eski sahnenin izini sil
                k = box_blur(y, 5)
                self.acc += 0.5 * (k - self.acc)
                self.acc_slow += 0.6 * (k - self.acc_slow)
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
        return out

    def _finish(self, out):
        cfg = self.cfg
        if cfg.local_contrast:
            out = local_contrast(out, cfg.detail, cfg.base)

        idx = np.clip(out * LUT_SCALE, 0, LUT_N - 1).astype(np.uint16)
        if cfg.auto_gain and self.n % 5 == 0:
            self._update_stretch(idx)
        if self.dither is not None:    # istatistikten sonra; genlik = bir yesil basamak (255/63)
            amp = 255.0 / 63.0 / self.gain
            idx = np.clip((out + self.dither * amp) * LUT_SCALE, 0, LUT_N - 1).astype(np.uint16)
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
        # hareket ederken YZ yok: gecikmesi ~100 ms fazla, bulanik karede ustunlugu de kalmiyor
        ai_ok = c.ai and self.denoiser is not None and not self.ai_disabled and not self.motion.moving
        old = self.mode
        if self.memory is not None and need > (c.memory_off if old == "memory" else c.memory_on):
            self.mode = "memory"
            if old != "memory":
                from nvg.memory import Tracker, Worker
                self.memory.reset()
                self.tracker, self.ai_ms = Tracker(), 0.0
                if self.threaded:
                    self.worker = Worker(self.memory, c, self.motion)
        elif old == "memory":
            self._stop_worker()
            self.mode = "deep" if (c.deep_dark and need > c.max_gain) else "normal"
        elif ai_ok:
            if c.deep_dark and need > c.ai_max_need:
                self.mode = "deep"
            elif self.mode == "deep":
                if need < 0.75 * c.ai_max_need:
                    self.mode = "ai" if need > c.ai_off else "normal"
            elif self.mode != "ai" and need > c.ai_on:
                self.mode = "ai"
            elif self.mode == "ai" and need < c.ai_off:
                self.mode = "normal"
        elif self.mode == "ai":
            self.mode = "deep" if (c.deep_dark and need > c.max_gain / 2) else "normal"
        elif self.mode == "normal" and c.deep_dark and need > c.max_gain:
            self.mode = "deep"
        elif self.mode == "deep" and need < c.max_gain / 2:
            self.mode = "normal"
        if self.mode != old:
            self.log(f"mod: {old} -> {self.mode} (gereken germe {need:.1f}x)")
