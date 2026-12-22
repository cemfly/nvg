"""Bas hareketi: temiz hafiza ile gurultulu yeni kare arasinda kayma, yana yatma (roll) ve yaklasma.

Konum (dy, dx, yx, yy, xy, xx): hafizadaki q noktasi yeni karede q + u(q)'dadir,
  u_y = dy + yx*(x-cx) + yy*(y-cy),   u_x = dx + xy*(y-cy) + xx*(x-cx)
Yatma th: yx = th, xy = -th. Yaklasma zm: yy = xx = zm. Yalniz bu dordu olculur. Sensorun satir satir okumasindan
gelen egilmeyi de serbestce olcmek denendi: karanlikta olcumu titretip %8 zarar verdi (22 Ara 2026).
Iki adim: (1) ceyrek cozunurlukte butun kaymalar denenir, en iyileri ve onceki hizin gosterdigi yer tam
karede puanlanir; (2) kazanan, kabadan inceye Gauss-Newton ile piksel altina indirilir. Hareketli nesneler
dayanikli agirlikla disarida kalir. Girdiler VST biriminde: karenin gurultusu 1.
Olcum (22 Ara 2026): gelen kareyi piksel alti oturtmak, agsiz cekirdegin puanini karanlikta 1.2-1.3 kat artirdi.
"""
import numpy as np

from nvg.pipeline import _half, big_blur, box_blur

LEVELS = (2, 1, 0)                 # 60, 120, 240 piksel
STEPS = (4, 3, 3)
MAX_SHIFT = 60
JERK = (0.25, 4.0)                 # hizin kareden kareye degisme payi (piksel): kendini ayarlar, bu sinirlarda
TURN_STD, ZOOM_STD = 0.004, 0.0025 # yatma ve yaklasmanin kare basina olagan degisimi
STILL = (0.0,) * 6
Z_MIN = 6.0                        # eslesmenin gurultuden ayrilma derecesi (std): altinda hareket olculemez
FIT_MIN = 0.45                     # dogru hizada ~1, yanlista ~0
SURE = 0.8                         # onceki hizin gosterdigi yer bu kadar uyuyorsa butun kaymalar aranmaz (Pi'de zaman)
_C = {}


def cubic(f):
    """Catmull-Rom agirliklari, f 0..1 -> (4, ...)"""
    f = np.asarray(f, np.float32)
    return np.stack([-.5 * f + f * f - .5 * f**3, 1 - 2.5 * f * f + 1.5 * f**3, .5 * f + 2 * f * f - 1.5 * f**3, -.5 * f * f + .5 * f**3])


# Lanczos-3'un (toplami 1) f'ye gore polinomu; w3..w5 simetriden: w5(f) = w0(1 - f)
SHARP = np.float32([[.0000249, .2053509, -.3130875, -.2591175, .7041457, -.4044743, .0671366],
                    [-.0000512, -.8242272, 1.1189360, .4479108, -1.1532193, .3988524, .0118550],
                    [1.0001032, -.0055976, -1.6843391, -.4316305, 1.6918200, -.4914766, -.0789915]])


def sharp6(f):
    f = np.asarray(f, np.float32)
    g = lambda c, t: sum(c[i] * t ** i for i in range(7))                              # noqa: E731
    return [g(SHARP[k], f) for k in (0, 1, 2)] + [g(SHARP[k], 1 - f) for k in (2, 1, 0)]


def _soft(v, a, b):
    """keskin kenarda tasma siniri: iki komsunun arasi + 2 gurultu + farkin %12'si, en cok 6 (parlak pencerenin
    dibinde siyah cizgi olmasin)"""
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    t = np.minimum(2 + .12 * (hi - lo), 6)
    return np.clip(v, lo - t, hi + t)


def pose6(dy, dx, th=0.0, zm=0.0, sy=0.0, sx=0.0):
    """kayma, yatma, yaklasma, okuma egilmesi -> genel konum"""
    return dy, dx, th, zm + sy, sx - th, zm


def place(a, dy, dx, yx=0.0, yy=0.0, xy=0.0, xx=0.0):
    """resample'in keskin (6 noktali) surumu, VST birimindeki kare icin: hafizaya giren kare bununla oturtulur.
    22 Ara 2026: 4 noktali kubik, ince ayrintinin %21'ini siliyordu; bu %11"""
    h, w = a.shape
    y, x = np.arange(h, dtype=np.float32)[:, None], np.arange(w, dtype=np.float32)[None]
    cy, cx = (h - 1) / 2, (w - 1) / 2
    ty = y + dy + yx * (x - cx) + yy * (y - cy)
    iy = np.floor(ty).astype(np.intp)
    p = [a[np.clip(iy - 2 + k, 0, h - 1), np.arange(w)[None]] for k in range(6)]
    b = _soft(sum(g * q for g, q in zip(sharp6(ty - iy), p)), p[2], p[3])
    tx = x + dx + xy * (y - cy) + xx * (x - cx)
    ix = np.floor(tx).astype(np.intp)
    p = [b[np.arange(h)[:, None], np.clip(ix - 2 + k, 0, w - 1)] for k in range(6)]
    return np.float32(_soft(sum(g * q for g, q in zip(sharp6(tx - ix), p)), p[2], p[3]))


def resample(a, dy, dx, yx=0.0, yy=0.0, xy=0.0, xx=0.0):
    """a(q + u(q)): yeni kareyi hafizanin izgarasina oturtur. Iki gecisli kubik; disarisi kenar tekrari"""
    h, w = a.shape
    y, x = np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32)
    cy, cx = (h - 1) / 2, (w - 1) / 2
    if yx == yy == xy == xx == 0:                              # yalniz oteleme: satir/sutun basina ayni agirlik
        iy, ix = int(np.floor(dy)), int(np.floor(dx))
        wy, wx = cubic(dy - iy), cubic(dx - ix)
        rows = [np.clip(np.arange(h) + iy - 1 + k, 0, h - 1) for k in range(4)]
        b = sum(wy[k] * a[rows[k]] for k in range(4))
        cols = [np.clip(np.arange(w) + ix - 1 + k, 0, w - 1) for k in range(4)]
        return np.float32(sum(wx[k] * b[:, cols[k]] for k in range(4)))
    ty = y[:, None] + dy + yx * (x - cx)[None] + yy * (y - cy)[:, None]
    iy = np.floor(ty).astype(np.intp)
    wy, xi = cubic(ty - iy), np.arange(w)[None]
    b = sum(wy[k] * a[np.clip(iy - 1 + k, 0, h - 1), xi] for k in range(4))
    tx = x[None] + dx + xy * (y - cy)[:, None] + xx * (x - cx)[None]
    ix = np.floor(tx).astype(np.intp)
    wx, yi = cubic(tx - ix), np.arange(h)[:, None]
    return np.float32(sum(wx[k] * b[yi, np.clip(ix - 1 + k, 0, w - 1)] for k in range(4)))


def _grid(n):
    if n not in _C:
        yy, xx = np.mgrid[:n, :n].astype(np.float32)
        c = (n - 1) / 2
        _C[n] = (yy - c, xx - c)
    return _C[n]


def _band(x):
    """buyuk olcekli isik farkini atar, tek tek cok guclu kenarlarin butun oyu almasini onler"""
    return np.clip(x - big_blur(x, 31), -12, 12)


def fit(tmpl, cur, dy, dx, noise=0.0, st=2):
    """tmpl(q), cur(q + d) ile ne kadar uyusuyor: (uyum, z). uyum: dogru hizada ~1, yanlista ~0; sablonun
    kendi gurultusu (noise: ortalama varyansi) enerjiden dusulur. z: eslesmenin gurultuye orani"""
    h, w = tmpl.shape
    ys, yc = (slice(0, h - dy, st), slice(dy, h, st)) if dy >= 0 else (slice(-dy, h, st), slice(0, h + dy, st))
    xs, xc = (slice(0, w - dx, st), slice(dx, w, st)) if dx >= 0 else (slice(-dx, w, st), slice(0, w + dx, st))
    m = tmpl[ys, xs]
    e = float(np.vdot(m, m)) + 1e-6
    s = float(np.vdot(m, cur[yc, xc]))
    return s / max(e - noise * m.size, 0.05 * e), st * s / e ** 0.5


def search(m, c, count=3):
    """en olasi kaba kaymalar: ceyrek cozunurlukte +-MAX_SHIFT'in tamami, sonra yari cozunurlukte +-2"""
    m2, c2 = np.float32(_half(m)), np.float32(_half(c))
    m4, c4 = np.float32(_half(m2)), np.float32(_half(c2))
    r = MAX_SHIFT // 4
    z = np.array([[fit(m4, c4, y, x, st=1)[1] for x in range(-r, r + 1)] for y in range(-r, r + 1)], np.float32)
    out = []
    for _ in range(count):
        y, x = np.unravel_index(int(np.argmax(z)), z.shape)
        z[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = -np.inf
        y, x = 2 * (y - r), 2 * (x - r)
        _, y, x = max((fit(m2, c2, y + i, x + j, st=1)[1], y + i, x + j) for i in range(-2, 3) for j in range(-2, 3))
        out.append((2 * y, 2 * x))
    return out


def refine(m, c, var, pose, pred, jerk):
    """kabadan inceye agirlikli Gauss-Newton. m, c: bant gecirilmis; var: hafizanin gurultu varyansi.
    pred: onceki hizla beklenen konum. Olcumun bilgisi (H) azsa sonuc ona dogru cekilir, coksa etkisi kalmaz.
    Doner: konum, (olcumun y ve x bilgisi)"""
    ms, cs, vs = [m], [c], [var]
    for _ in range(max(LEVELS)):
        ms.append(_half(ms[-1])), cs.append(_half(cs[-1])), vs.append(_half(vs[-1]) / 4)
    dy, dx, *lin = pose
    for lev, steps in zip(LEVELS, STEPS):
        t, q, k = np.float32(ms[lev]), np.float32(cs[lev]), 2.0 ** lev
        n, noise = t.shape[0], vs[lev] + 0.25 ** lev
        Y, X = _grid(n)
        s = box_blur(t, 3) if lev == 0 else t
        gy, gx = np.zeros_like(s), np.zeros_like(s)
        gy[1:-1], gx[:, 1:-1] = (s[2:] - s[:-2]) / 2, (s[:, 2:] - s[:, :-2]) / 2
        A = np.stack([gy, gx, gy * X - gx * Y, gy * Y + gx * X]).reshape(4, -1)
        prior = np.float64([(k / jerk) ** 2, (k / jerk) ** 2, TURN_STD ** -2, ZOOM_STD ** -2])
        for _ in range(steps):
            e = resample(q, dy / k, dx / k, *lin) - t
            z2 = (9 * box_blur(e, 3) ** 2 / noise)
            uy, ux = Y + dy / k + lin[0] * X + lin[1] * Y, X + dx / k + lin[2] * Y + lin[3] * X
            lim = (n - 1) / 2 - 1
            ok = (np.abs(uy) <= lim) & (np.abs(ux) <= lim)
            wt = (ok / (noise * (1 + z2 / 9.0) ** 2)).ravel()
            H = (A * wt) @ A.T
            info = H[0, 0], H[1, 1]
            off = np.float64([(dy - pred[0]) / k, (dx - pred[1]) / k, (lin[0] - lin[2]) / 2 - (pred[2] - pred[4]) / 2,
                              (lin[1] + lin[3]) / 2 - (pred[3] + pred[5]) / 2])
            d = -np.linalg.solve(H + np.diag(prior), (A * wt) @ e.ravel() + prior * off)
            d[:2] = np.clip(d[:2], -2, 2)
            dy, dx = dy + k * d[0], dx + k * d[1]
            th, zm = np.clip(d[2:], -.03, .03)
            lin = [lin[0] + th, lin[1] + zm, lin[2] - th, lin[3] + zm]
            if np.abs(d[:2]).max() < 0.02 and np.abs(d[2:]).max() * n < 0.04:
                break
    return tuple(float(v) for v in (dy, dx, *lin)), info


class Tracker:
    """find(mem, cur, var, base) -> konum ya da None (emin degil ve donuyordu: hafiza silinsin).
    base: son karenin hafiza izgarasina gore konumu; vel: kareler arasi hareket (piksel)"""

    def __init__(self):
        self.vel, self.lost, self.score, self.z, self.jerk = (0.0, 0.0), 0, 0.0, 0.0, 1.0

    def find(self, mem, cur, var, base=STILL):
        m, c = _band(np.float32(mem)), _band(np.float32(cur))
        by, bx, *lin = base
        noise = float(np.mean(var))
        guess = int(np.rint(by + self.vel[0])), int(np.rint(bx + self.vel[1]))
        score, z = fit(m, c, *(int(np.clip(v, -MAX_SHIFT, MAX_SHIFT)) for v in guess), noise=noise, st=2)
        cand = {guess, (0, 0), *([] if score > SURE and z > 2 * Z_MIN else search(m, c))}
        near = {(y + i, x + j) for y, x in cand for i, j in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))}
        best = max(near, key=lambda d: fit(m, c, *d, st=3)[1])
        pred = (by + self.vel[0], bx + self.vel[1], *lin)
        far = max(abs(best[0] - pred[0]), abs(best[1] - pred[1])) > 3 * self.jerk + 1      # ani hareket: gecmise guvenme
        jerk = JERK[1] * 4 if far else self.jerk
        pose, info = refine(m, c, var, (float(best[0]), float(best[1]), *lin), pred, jerk)
        n = tuple(int(np.clip(round(v), -MAX_SHIFT, MAX_SHIFT)) for v in pose[:2])
        self.score, self.z = fit(m, c, *n, noise=noise, st=1)
        sane = max(abs(pose[0]), abs(pose[1])) <= MAX_SHIFT and max(abs(v) for v in pose[2:]) < .15
        if sane and self.score >= FIT_MIN and self.z >= Z_MIN:
            miss = 0.0                                   # hizin olculen degisimi (tahmine cekilmeden onceki hali)
            for i in (0, 1):
                raw = (pose[i] - pred[i]) * (1 + 1 / (jerk ** 2 * max(info[i], 1e-3)))
                miss += max(raw ** 2 - 1 / max(info[i], 1e-3), 0.0) / 2
            up = miss > self.jerk ** 2
            self.jerk = float(np.clip((self.jerk ** 2 + (.6 if up else .15) * (miss - self.jerk ** 2)) ** .5, *JERK))
            self.lost, self.vel = 0, (pose[0] - by, pose[1] - bx)
            return pose
        self.lost += 1
        turning = max(abs(self.vel[0]), abs(self.vel[1])) > 1.5
        if not turning:                                  # duruyordu: tutunacak ayrinti yok, duruyor say
            self.vel = (0.0, 0.0)
            return base
        if self.lost <= 2:                               # kisa kayip: kafa bir karede durmaz, ayni hizla surdur
            return (by + self.vel[0], bx + self.vel[1], *lin)
        self.vel = (0.0, 0.0)
        return None
