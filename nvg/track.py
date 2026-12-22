"""Bas hareketi: temiz hafiza ile gurultulu yeni kare arasinda kayma, yana yatma (roll) ve yaklasma.

Konum (dy, dx, yx, yy, xy, xx): hafizadaki q noktasi yeni karede q + u(q)'dadir,
  u_y = dy + yx*(x-cx) + yy*(y-cy),   u_x = dx + xy*(y-cy) + xx*(x-cx)
Yatma th: yx = th, xy = -th. Yaklasma zm: yy = xx = zm. Yalniz bu dordu olculur. Sensorun satir satir okumasindan
gelen egilmeyi de serbestce olcmek denendi: karanlikta olcumu titretip %8 zarar verdi (22 Ara 2026).
Iki adim: (1) kaba kayma: onceki hizin gosterdigi yer tutmuyorsa ceyrek cozunurlukte butun kaymalar denenir;
(2) kazanan, kabadan inceye Gauss-Newton ile piksel altina indirilir. Girdiler VST biriminde: karenin gurultusu 1.
Kare 36 bolgeye ayrilir ve her bolgenin sozu sinirlidir: onunden gecen yakin, parlak biri (karenin 2/3'u bile olsa)
izleyiciyi kapamaz. Donuste kare bulaniktir; keskin hafiza once ayni kadar bulandirilir, sonra karsilastirilir.
Olcum (22 Ara 2026): gelen kareyi piksel alti oturtmak, agsiz cekirdegin puanini karanlikta 1.2-1.3 kat artirdi.
Yakin kisi gecerken izleyici hatasi 3-8 pikselden 0.2'ye, ani donuste 1-2.4 pikselden 0.2'ye indi.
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
SURE = 0.7                         # onceki hizin gosterdigi yer puanin bu kadarini aliyorsa baskasi aranmaz (Pi'de zaman)
CAP, FLOOR = 100.0, 8.0            # 40x40 bolgenin oyu: en cok CAP/2 lehte, FLOOR aleyhte
FADE = (1.0, 0.7, 0.5, 0.35, 0.25, 1.5, 2.2, 3.3, 5.0)  # uyumun butun bolgelerde ortak carpani, veriden secilir: bulanik
                                   # karede zayiflar, isik aniden acilinca guclenir
VOTE, SHARE, SAY = 3.0, 0.25, 5    # bolge oyunu bu farkla verir; arka plana en az bu pay ve bu kadar bolge yeter
MODEL, ODD = 0.15, 16.0            # ince olcum: bolgeler arasi olagan sapma (px); bundan (^2 kat) cok sapan sayilmaz
SMEAR = 3.0                        # hafiza ile karenin bulanikligi bundan (px) cok farkliysa esitlenir
CROSS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
RING = tuple((y, x) for y in range(-4, 5, 2) for x in range(-4, 5, 2))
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


def fit(tmpl, cur, dy, dx, noise=0.0):
    """tmpl(q), cur(q + d) ile ne kadar uyusuyor: (uyum, z). uyum: dogru hizada ~1, yanlista ~0; sablonun
    kendi gurultusu (noise: ortalama varyansi) enerjiden dusulur. z: eslesmenin gurultuye orani"""
    h, w = tmpl.shape
    ys, yc = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xc = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    m = tmpl[ys, xs]
    e = float(np.vdot(m, m)) + 1e-6
    s = float(np.vdot(m, cur[yc, xc]))
    return s / max(e - noise * m.size, 0.05 * e), s / e ** 0.5


def blocks(tmpl, cur, dy, dx, noise):
    """40x40 bolge basina (36): sablonun gurultusuz enerjisi, uyusma toplami, ham enerji, karenin gurultusuz enerjisi.
    Sablonun cift satir ve sutunlari kullanilir (C yolu bunlari bir kez ayirip bitisik okur)"""
    y, x = (np.arange(max(-d, 0) + (max(-d, 0) & 1), 240 - max(d, 0), 2) for d in (dy, dx))
    m, c = tmpl[np.ix_(y, x)], cur[np.ix_(y + dy, x + dx)]
    b = ((y // 40 * 6)[:, None] + x // 40).ravel()
    e, s, seen, k = (np.bincount(b, v.ravel(), 36) for v in (m * m, m * c, c * c, np.ones_like(m)))
    return np.maximum(e - noise * k, 0), s, e, seen - k


def block_noise(var):
    """hafizanin gurultusu bolge bolge: kenarda yeni gorunen yer gurultulu, ortasi temizdir"""
    return var[::2, ::2].reshape(6, 20, 6, 20).mean(axis=(1, 3), dtype=np.float64).ravel()


def quality(own, s, e, seen):
    """kaymanin puani: 'burada ayni sey var' ile 'ilgisiz' arasindaki olabilirlik farki, bolge basina sinirli.
    Karede sablonun aciklamadigi parlaklik (seen > own) puani dusurur. 22 Ara 2026'ya kadar dusurmuyordu: karanlikta
    tek lamba varken lambayi pencereye daha cok sokan yanlis kayma dogrudan yuksek puan aliyor, izleyici 3-30 piksel
    kaciyordu (sahne 010). Doner: puan, erisilebilecek en buyuk puan, uyusan ve soz sahibi bolge sayisi, bolgelerin puani"""
    r = own / (e + 1e-6)                                                     # sablon gurultuluyse sozu o kadar az
    w = r * np.minimum(1, CAP / np.maximum(r * own, CAP))
    f = np.array(FADE)[:, None]
    q = np.maximum(w * (f * s - np.maximum(f * f * own, seen) / 2) / np.maximum(f * f, 1), -FLOOR)
    i = int(np.argmax(q.sum(axis=1)))
    say = own * own > 25 * (e + 1e-6)
    yes = say & (s > .6 * FADE[i] * own) & (s * s > 9 * e)
    return float(q[i].sum()), float((w * own).sum()) / 2, int(yes.sum()), int(say.sum()), q[i]


def smear(a, vy, vx):
    """(vy, vx) boyunda duz hareket bulanikligi: iki uclu gecisle 9 esit ornek"""
    for f in (1 / 3, 1 / 9):
        a = (a + resample(a, f * vy, f * vx) + resample(a, -f * vy, -f * vx)) / 3
    return np.float32(a)


def common(H, b, prior, off, k):
    """bolgelerin (36) denklemlerinden ortak hareket. Her bolgenin MODEL kadar kendi sapmasi olabilir (derinlik, okuma
    egilmesi); bu sapma denklemden elenir, boylece cok dokulu tek bolge cozumu cekemez. Ortak hareketten cok ayrilan
    bolge (yakindan gecen insan) sayilmaz. Doner: adim, kullanilan bilgi (4, 4)"""
    s2, h, eye = max(MODEL / k, .05) ** 2, H[:, :2, :2], np.eye(2)
    G = H[:, :, :2] @ np.linalg.inv(eye / s2 + h)
    own, rhs = H - G @ H[:, :2], b - np.einsum("nij,nj->ni", G, b[:, :2])
    M, d = np.linalg.inv(h + s2 * (h @ h) + .01 * eye), np.zeros(4)
    for _ in range(3):
        r = (b + H @ d)[:, :2]
        w = 1 / (1 + np.einsum("ni,nij,nj->n", r, M, r) / ODD) ** 2
        A = np.einsum("n,nij->ij", w, own)
        d = -np.linalg.solve(A + np.diag(prior), w @ rhs + prior * off)
    return d, A


def search(m, c, count=3):
    """en olasi kaba kaymalar: ceyrek cozunurlukte +-MAX_SHIFT'in tamami, sonra yari cozunurlukte +-2"""
    m2, c2 = np.float32(_half(m)), np.float32(_half(c))
    m4, c4 = np.float32(_half(m2)), np.float32(_half(c2))
    r = MAX_SHIFT // 4
    z = np.array([[fit(m4, c4, y, x)[1] for x in range(-r, r + 1)] for y in range(-r, r + 1)], np.float32)
    out = []
    for _ in range(count):
        y, x = np.unravel_index(int(np.argmax(z)), z.shape)
        z[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = -np.inf
        y, x = 2 * (y - r), 2 * (x - r)
        _, y, x = max((fit(m2, c2, y + i, x + j)[1], y + i, x + j) for i in range(-2, 3) for j in range(-2, 3))
        out.append((2 * y, 2 * x))
    return out


def refine(m, c, var, pose, pred, jerk, soft=(0.0, 0.0), sharp=False):
    """kabadan inceye agirlikli Gauss-Newton. m, c: bant gecirilmis; var: hafizanin gurultu varyansi.
    pred: onceki hizla beklenen konum. Olcumun bilgisi (H) azsa sonuc ona dogru cekilir, coksa etkisi kalmaz.
    soft: bulanikliklari esitlemek icin hafizaya (sharp ise kareye) eklenecek hareket bulanikligi (px); varsa ince
    ayrinti zaten yoktur, tam cozunurluk atlanir. Doner: konum, (olcumun y ve x bilgisi)"""
    ms, cs, vs = [m], [c], [var]
    for lev in range(max(LEVELS)):
        ms.append(_half(ms[-1])), cs.append(_half(cs[-1])), vs.append(_half(vs[-1]) / 4)
        if lev == 0 and any(soft):
            a = cs if sharp else ms
            a[1] = smear(np.float32(a[1]), soft[0] / 2, soft[1] / 2)
    dy, dx, *lin = pose
    for lev, steps in zip(LEVELS, STEPS) if not any(soft) else ((2, 4), (1, 4)):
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
            part = lambda v: v.reshape(-1, 6, n // 6, 6, n // 6).sum(axis=(2, 4), dtype=np.float64).reshape(-1, 36)      # noqa: B023, E731
            H = np.stack([part(a * wt * A) for a in A]).transpose(2, 0, 1)                      # (36, 4, 4)
            # sablonun gurultusu da egim gibi gorunur ve 'kayma yok' der: bolgenin sozu gercek ayrinti payi kadar
            real = 1 - part(wt * vs[lev].ravel())[0] * (1 if lev else 2 / 27) / np.maximum(H[:, 0, 0] + H[:, 1, 1], 1e-9)
            real = np.maximum(real, 0)
            off = np.float64([(dy - pred[0]) / k, (dx - pred[1]) / k, (lin[0] - lin[2]) / 2 - (pred[2] - pred[4]) / 2,
                              (lin[1] + lin[3]) / 2 - (pred[3] + pred[5]) / 2])
            d, H = common(H * real[:, None, None] ** 2, part(A * wt * e.ravel()).T * real[:, None], prior, off, k)
            info = H[0, 0], H[1, 1]
            d[:2] = np.clip(d[:2], -2, 2)
            dy, dx = dy + k * d[0], dx + k * d[1]
            th, zm = np.clip(d[2:], -.03, .03)
            lin = [lin[0] + th, lin[1] + zm, lin[2] - th, lin[3] + zm]
            if np.abs(d[:2]).max() < 0.02 and np.abs(d[2:]).max() * n < 0.04:
                break
    return tuple(float(v) for v in (dy, dx, *lin)), info


class Tracker:
    """find(mem, cur, var, base, share, soft) -> konum ya da None (emin degil ve donuyordu: hafiza silinsin).
    base: son karenin hafiza izgarasina gore konumu; share: pozlamanin kare suresine orani; soft: hafizadaki hareket
    bulanikligi (y, x piksel); vel: kareler arasi hareket (piksel)"""

    def __init__(self):
        self.vel, self.lost, self.score, self.z, self.jerk = (0.0, 0.0), 0, 0.0, 0.0, 1.0

    def choose(self, m, c, noise, by, bx):
        """kaba kayma. Kare iki katman olabilir: arka plan ve onunden gecen biri. Her bolge kendini daha iyi aciklayan
        harekete oy verir; kafanin onceki hareketi oylarin dortte birini aliyorsa arka plan odur"""
        lim = lambda v, a=232: int(np.clip(np.rint(v), -a, a))                                # noqa: E731
        guess = lim(by + self.vel[0], MAX_SHIFT), lim(bx + self.vel[1], MAX_SHIFT)

        def best(places):
            return max(((d, quality(*blocks(m, c, *d, noise))) for d in ((lim(y), lim(x)) for y, x in places)), key=lambda v: v[1][0])
        near, q = best((guess[0] + i, guess[1] + j) for i, j in CROSS)
        if q[0] > SURE * q[1] and q[3] > SAY:
            return near
        ring = best((guess[0] + i, guess[1] + j) for i, j in RING)[0]
        other, o = best((y + i, x + j) for y, x in ((0, 0), ring, *search(m, c)) for i, j in CROSS)
        if q[0] >= o[0]:
            return near
        d = q[4] - o[4]
        mine, theirs = int((d > VOTE).sum()), int((d < -VOTE).sum())
        return near if mine >= max(SAY, SHARE * (mine + theirs)) else other

    def find(self, mem, cur, var, base=STILL, share=0.0, soft=(0.0, 0.0)):
        m, c = _band(np.float32(mem)), _band(np.float32(cur))
        by, bx, *lin = base
        noise, local = float(np.mean(var)), block_noise(var)
        best = self.choose(m, c, local, by, bx)
        fy, fx = (best[0] - by) * share, (best[1] - bx) * share                                # karenin kendi bulanikligi
        gap = fy * fy + fx * fx - soft[0] ** 2 - soft[1] ** 2
        add, sharp = (0.0, 0.0), gap < 0
        if abs(gap) > SMEAR ** 2:
            ay, ax = soft if sharp else (fy, fx)
            f = (abs(gap) / (ay * ay + ax * ax)) ** .5
            add = ay * f, ax * f
        pred = (by + self.vel[0], bx + self.vel[1], *lin)
        far = max(abs(best[0] - pred[0]), abs(best[1] - pred[1])) > 3 * self.jerk + 1      # ani hareket: gecmise guvenme
        jerk = JERK[1] * 4 if far else self.jerk
        pose, info = refine(m, c, var, (float(best[0]), float(best[1]), *lin), pred, jerk, add, sharp)
        n = tuple(int(np.clip(round(v), -MAX_SHIFT, MAX_SHIFT)) for v in pose[:2])
        self.score, self.z = fit(m, c, *n, noise=noise)
        sane = max(abs(pose[0]), abs(pose[1])) <= MAX_SHIFT and max(abs(v) for v in pose[2:]) < .15
        yes, say = quality(*blocks(m, c, *n, local))[2:4]
        if sane and (self.score >= FIT_MIN and self.z >= Z_MIN or say > SAY and yes >= max(SAY, SHARE * say)):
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
