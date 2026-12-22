"""0.6 cekirdegi: hafiza + hareket kapisi + uc olcekli tablo, istege bagli kucuk ag. Referans (numpy) surumu;
hizli yol nvg/core.c, egitim esi ai/core_model.py. Ucunun esitligi testlerde sinanir.

Lite 3'ten gelen fikirler: hareket gorunen kareye hemen girer ama hafizaya ancak kalici olunca yazilir;
uzamsal duzeltme yalniz gosterilir, hafizaya girmez. Farklar (22 Ara 2026, docs/inceleme):
  - kapinin toleransi parlakliga degil kenar egimine bagli (Lite 3 los zeminde yuruyen insani siliyordu)
  - zayif ama israrli degisim de kabul edilir (hayalet kalmasin)
  - gelen kare piksel altina oturtulur, hafiza yalniz tam piksel kayar; roll ve yaklasma da izlenir
  - gurultu kazanctan hesaplanir, birim pozlamadan bagimsiz: her isikta ayni hat
"""
import numpy as np

from nvg import track
from nvg.pipeline import _half, box_blur, shift_fill

SHOT_G, READ_G, READ_0 = 0.00302, 0.0576, 0.337   # DN varyansi = SHOT_G*g*isaret + (READ_G*g)^2 + READ_0^2 (10x-22x kayitlari)
REF_US, REF_GAIN = 66351.0, 21.787                # isik birimi: bu pozlama ve kazanctaki DN
MIN_WEIGHT, R_MAX = 0.018, 1.5
SLOPE, LEVEL = 0.25, 0.0                          # kapi toleransi: hizalama hatasi (piksel), oransal isik oynamasi
PERSIST, PERSIST_G, ADOPT = 5, 0.12, 0.35         # kapi bu kadar kare ust uste acik kalirsa hafiza yenilenir
BLOCK, BLOCK_WIDE = 3.9, 4.5                      # kapinin 6x6 kanit esigi (std): agla, agsiz (kanit komsulara yayilirken)
BLUR_MIN, BLUR_K = 2.0, 2.5                       # hafiza gelen kareden bu kadar piksel bulaniksa guveni dusurulur
TURN_MAX = 0.004                                  # hafiza bundan fazla donuk/olcekli kalirsa yeniden ornenir (~0.5 px kenarda)
LIGHT_MAX, LIGHT_Z, LIGHT_MIN = 0.06, 3.0, 1.0    # isik titremesi, tek blok: en cok bu oran; anlamlilik; en az isaret (DN)
LIGHT_WIDE, LIGHT_RATE = 0.15, 0.10               # butun kare + bant: en cok bu oran; hafiza yeni isiga kare basina bu payla yaklasir
JUMP = (8.0, 0.12, 0.5, 0.5, 1.7, 0.3)            # ani isik, light_jump: anlamlilik (std); blokta en az degisim; uyan blok payi;
                                                  # en az ortanca log2 oran (%40; lamba titremesi bunun altinda); aciklanamayan: gurultu kati, blok dokusunun payi
SPECK, SPECK_KEEP = 5.0, 0.25                     # komsularinin hepsini bundan az (gurultu) asan yalniz piksel benektir
HID = 2
LUT_VERSION, LUT_SIZE = 3, 16 * 12 * 8 * 4


def split(pose):
    """konum -> tam piksel (hafiza kayar), kalan (gelen kareye uygulanir)"""
    dy, dx, yx, yy, xy, xx = pose
    ny, nx = int(np.rint(dy)), int(np.rint(dx))
    return ny, nx, (dy - ny - yx * nx - yy * ny, dx - nx - xy * ny - xx * nx, yx, yy, xy, xx)


def exposure_scale(us, gain):
    """karenin DN'ini ortak isik birimine ceviren carpan"""
    return REF_US * REF_GAIN / max(us * gain, 1.0)


def noise(gain=REF_GAIN, scale=1.0):
    """(k, r): ortak birimde varyans = k*isaret + r^2"""
    return SHOT_G * gain * scale, float(np.hypot(READ_G * gain, READ_0)) * scale


def vst(s, k, r):
    """gurultuyu her isikta 1 yapan donusum"""
    return np.float32(2.0 / k * np.sqrt(np.maximum(k * s + r * r, 0.0)))


def unvst(v, k, r):
    return np.float32(((0.5 * k * np.maximum(v, 0.0)) ** 2 - r * r) / k)


def light_ratio(m, d, sd):
    """isigin degisimi (B, B): hafizanin ve karenin carpanlari. Once butun kare, sonra yatay bantlar (lambanin 100 Hz
    titremesi satir satir okumada bant olur), en son tek tek bloklar olculur. m: isaret, d: ortanca fark, sd: d'nin
    gurultusu; blok basina. Cok blok birlikte olctugu icin 0.01 gurultu birimlik kayma bile gorulur; hareketli nesnenin
    bloklari sayilmaz. Kare ve bant degisimi kareden cikarilir (ekran titremez), hafiza ona yavasca yaklasir. Blok
    degisimi kareden cikarilmaz, hafizaya eklenir: iri, sonuk bir insan isik sanilsa bile ekrandan silinmez"""
    a, b, n = np.maximum(m, 0) / sd, d / sd, len(m)                    # b = a * oran + N(0, 1)
    g, h = 0.0, np.zeros(n)
    for _ in range(4):
        w = a / (1 + ((b - a * g) / 3) ** 2) ** 2
        g = (w * b).sum() / ((w * a).sum() + 1)
    g *= max(0.0, 1 - 4 / max(g * g * (w * a).sum(), 1e-6))            # olcum hatasi kadarsa ekran oynamasin
    b = b - a * g
    for _ in range(3):
        w = a / (1 + ((b - a * h[:, None]) / 3) ** 2) ** 2
        info = (w * a).sum(axis=1)
        h = (w * b).sum(axis=1) / (info + 1)
    h *= max(0.0, 1 - (n - 2) / max((h * h * info).sum(), 1e-6))       # James-Stein: bant yoksa 0'a iner
    wide = np.clip(g + h, -LIGHT_WIDE, LIGHT_WIDE)[:, None]
    z = b - a * h[:, None]
    p = np.pad(np.where((np.abs(z) > LIGHT_Z) & (m > LIGHT_MIN), z * sd / np.maximum(m, LIGHT_MIN), 0.0), 1, mode="edge")
    own = np.median(np.stack([p[1 + i:1 + n + i, 1 + j:1 + n + j] for i in (-1, 0, 1) for j in (-1, 0, 1)]), axis=0)
    own = np.clip(own, -LIGHT_MAX, LIGHT_MAX)
    keep = 1 + LIGHT_RATE * wide + own
    return np.float32(keep), np.float32(keep / (1 + wide + own))


def match_light(mem, cur, var, k, r):
    """hafiza ile kareyi ayni isiga getirir; doner: (hafiza, kare). Isigin titremesi mekanda yumusaktir, nesne keskin
    kenarli ve yereldir: 16x16 bloklarin ortanca farkindan ayrilir. Boylece kapi titreme icin bosuna acilmaz.
    22 Ara 2026, gercek kayitlar: yalniz bloklarla 0.47 gurultu biriminden kucuk kayma gorulmuyordu, kapi onu kovaliyordu;
    kare ve bant olcumuyle sifirlandi (k8 puani 568 -> 862). Titreme kareden cikarilinca ekran %15-40 daha sakin"""
    lin, new = unvst(mem, k, r), unvst(cur, k, r)
    q = lambda a: a[::2, ::2].reshape(15, 8, 15, 8).transpose(0, 2, 1, 3).reshape(15, 15, 64)      # noqa: E731
    m, d = q(lin).mean(axis=2), np.median(q(new - lin), axis=2)
    ratio = light_ratio(m, d, 1.25 / 8 * np.sqrt((k * np.maximum(m, 0) + r * r) * (1 + q(var).mean(axis=2))))
    x = np.clip((np.arange(240, dtype=np.float32) + .5) / 16 - .5, 0, 14)
    i = np.minimum(x.astype(np.intp), 13)
    f, out = (x - i).astype(np.float32), []
    for v, g in zip((lin, new), ratio):
        g = g[i] + f[:, None] * (g[i + 1] - g[i])
        g = g[:, i] + f * (g[:, i + 1] - g[:, i])
        out.append(vst(np.where(v > 0, v * g, v), k, r))
    return out


def light_jump(mem, cur, var, k, r):
    """lamba acildi, sondu, farlar gecti: isik %40'tan cok degisti ama sahne ayni. Hafizayi silmek yerine 16x16 bloklarda
    yeni isiga carpar. Doner: (hafiza, varyansi) ya da degisim yoksa None. Yanlis alarm hafizayi bozar, o yuzden kosul agir:
    degisimi gorebilecek bloklarin en az yarisi degismis ve her birinin dokusu tek carpanla aciklaniyor olmali (yakindan
    gecen insan, donen kafa aciklanmaz). Karanlik ya da uymayan blok komsusunun carpanini alir; hafizanin gurultusu da
    carpilir, parlamada guveni duser. 22 Ara 2026, 5 gercek sahne: degisimden sonraki karede, hep o isikta olsaydi alacagi
    puanin kaci: 8 kat sonus 0.13 -> 2.0, lamba sondu 0.21 -> 1.8, lamba yandi 0.32 -> 0.49, 1.5 kat artis 0.24 -> 0.81.
    Eskiden bu hal 0.5-0.8 sn suruyordu"""
    z, least, share, half, fit, rest = JUMP
    B = lambda a: a.reshape(15, 16, 15, 16).transpose(0, 2, 1, 3).reshape(15, 15, 256)                      # noqa: E731
    lin = unvst(mem, k, r)
    L, S, V = B(lin), B(unvst(cur, k, r)), B(var)
    P, lm, sm = np.maximum(L, 0), np.maximum(L.mean(axis=2), 0), np.maximum(S.mean(axis=2), 0)
    own, d = k * P + r * r, np.abs((S - L).mean(axis=2))
    top = np.maximum(lm, sm)
    see = least * top > z * np.sqrt((k * top + r * r) / 256)                                                # sozu olan bloklar
    hot = (d > z * np.sqrt((own * (1 + V)).mean(axis=2) / 256)) & (d > least * np.maximum(lm, .5))
    if see.sum() < 6 or (hot & see).sum() < share * see.sum():
        return None
    g = np.clip((P * S).sum(axis=2) / np.maximum((P * P).sum(axis=2), 1e-3), 1 / 32, 32)
    x = np.tile(np.arange(16) - 7.5, 16)
    y, own = np.sort(x), k * g * P.mean(axis=2) + r * r + g * g * (V * own).mean(axis=2)
    even = lambda a: ((a * a).sum(axis=2) - ((a @ x) ** 2 + (a @ y) ** 2) / (x @ x)) / 256                   # noqa: E731
    left = even(S - g[..., None] * L)                                      # isigin blok icindeki egimi hata sayilmaz
    ok = hot & (left < np.maximum(fit * own, rest * (even(S) - S.mean(axis=2) ** 2)))
    if (ok & see).sum() < share * see.sum() or np.median(np.abs(np.log2(g[ok & see]))) < half:
        return None
    lg, on = np.where(ok, np.log2(g), 0.0), ok.astype(np.float64)
    for _ in range(4):
        near = lambda a: sum(np.pad(a, 1)[1 + i:16 + i, 1 + j:16 + j] for i in (-1, 0, 1) for j in (-1, 0, 1))      # noqa: E731
        s, c = near(lg * on), near(on)
        new = (on == 0) & (c >= 2)
        lg, on = np.where(new, s / np.maximum(c, 1), lg), np.where(new, 1.0, on)
    x = np.clip((np.arange(240, dtype=np.float32) + .5) / 16 - .5, 0, 14)
    i = np.minimum(x.astype(np.intp), 13)
    f, a = (x - i).astype(np.float32), np.float32(np.exp2(lg))
    a = a[i] + f[:, None] * (a[i + 1] - a[i])
    G, P = a[:, i] + f * (a[:, i + 1] - a[:, i]), np.maximum(lin, 0)
    v = var * G * G * (k * P + r * r) / (k * G * P + r * r) + .004
    return vst(lin * G, k, r), np.float32(np.minimum(v, 1))


def slope(m):
    """hafizada bir piksellik kaymanin yaratacagi en buyuk fark, 3x3 arti cevrede"""
    p = np.pad(box_blur(m, 3), 1, mode="edge")
    g = np.maximum(np.abs(p[1:-1, 2:] - p[1:-1, :-2]), np.abs(p[2:, 1:-1] - p[:-2, 1:-1])) * 0.5
    q = np.pad(g, 1, mode="edge")
    return np.maximum.reduce([g, q[:-2, 1:-1], q[2:, 1:-1], q[1:-1, :-2], q[1:-1, 2:]])


def widen(a):
    """3x3 en buyuk"""
    p = np.pad(a, 1, mode="edge")
    p = np.maximum.reduce([p[:, 1:-1], p[:, :-2], p[:, 2:]])
    return np.maximum.reduce([p[1:-1], p[:-2], p[2:]])


def gate(cur, mem, var, black, speed, wide=False):
    """0..1: bu piksel gercekten degisti mi? (tek piksel, 3x3 ve 6x6 kanit). wide: 6x6 kanit 2 piksel cevresine de
    gecerli, esigi daha yuksek; hedefin kenari ortasiyla birlikte acilir. 22 Ara 2026: agsiz cekirdekte sonuk yuruyenin
    (1.5 gurultu) ekranda kalani 0.33 -> 0.47, 1 gurultuluk hayalet 0.43 -> 0.25; duran goruntu ayni. Ag kendi karariyla
    zaten yapiyor (eski kapiyla egitildi): onda kapali"""
    delta = cur - mem
    z = delta / np.sqrt(1 + var + (LEVEL * (mem - black)) ** 2 + (SLOPE * slope(mem)) ** 2)
    near, single = np.abs(box_blur(z, 3)) * 3, np.abs(z)
    thr = (BLOCK_WIDE if wide else BLOCK) + 1.9 * min(1.0, speed / 2.0)
    block = np.abs(box_blur(_half(z), 3))
    block = ((widen(block) if wide else block) * 6 - thr).repeat(2, 0).repeat(2, 1)
    g = np.clip(np.maximum(np.maximum(near - 4.4, single - 5.7), np.minimum(block, near)) * .85, 0, 1)
    return np.float32(g * np.minimum(box_blur(g, 3) * 2.25 + np.maximum(single - 4, 0), 1))


def fuse(cur, mem, var, hold, g0, dg=0.0, ds=0.0):
    """(gosterilecek birlesim, gurultu varyansi, yeni hafiza, varyansi, israr sayaci)"""
    g = np.clip(g0 + dg, 0, 1)
    hold = np.clip(hold + np.where((box_blur(g, 3) > PERSIST_G) | (g > .5), 1, -1), 0, PERSIST + 1)
    adopt = np.clip(np.clip(hold - (PERSIST - 1), 0, 1) + ds, 0, 1)
    base = np.maximum(var / (1 + var), MIN_WEIGHT)
    w = np.maximum(base, g)
    save = np.maximum(np.where(adopt > 0, base, base * (1 - g)), adopt * np.maximum(g, ADOPT))
    delta = cur - mem
    return tuple(np.float32(a) for a in (mem + w * delta, (1 - w) ** 2 * var + w * w, mem + save * delta,
                                         (1 - save) ** 2 * var + save * save, hold))


def lut_correction(x, sigma, table):
    """Lite 3 tablosu: uc ayrinti bandindan cikarilacak gurultu (gurultu biriminde, +-R_MAX)"""
    a = box_blur(x, 3)
    b = box_blur(a, 5)
    hi, mid, broad = (x - a) / sigma, (a - b) / sigma, (b - box_blur(b, 7)) / sigma
    i = np.minimum(np.abs(hi) * 3, 15).astype(np.int32) * 12 + np.minimum(np.abs(mid) * 9, 11).astype(np.int32)
    i = i * 8 + np.minimum(np.abs(broad) * 12, 7).astype(np.int32)
    i = i * 4 + np.clip(box_blur(np.abs(mid), 3) * 6 - 1, 0, 3).astype(np.int32)
    k = table[0].take(i) * hi + table[1].take(i) * mid + table[2].take(i) * broad
    return np.clip(k * (1 - .26 * np.clip(np.abs(mid) + np.abs(broad) - .7, 0, 1)), -R_MAX, R_MAX)


def despeckle(x, sigma):
    """tek piksellik gurultu benekleri: 8 komsusunun hepsinden parlak ya da karanlik, ama az farkla. Uzaktaki tek
    noktalik isik (farki SPECK gurultuden buyuk) aynen kalir"""
    p = np.pad(x, 1, mode="edge")
    n = [p[1 + a:p.shape[0] - 1 + a, 1 + b:p.shape[1] - 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    hi, lo, lim = np.maximum.reduce(n), np.minimum.reduce(n), SPECK * sigma
    up, dn = x - hi, lo - x
    out = np.where((up > 0) & (up < lim), hi + SPECK_KEEP * up, x)
    return np.float32(np.where((dn > 0) & (dn < lim), lo - SPECK_KEEP * dn, out))


def load_table(path):
    with np.load(path, allow_pickle=False) as z:
        if z["version"].item() != LUT_VERSION:
            raise ValueError("tablo surumu yanlis")
        t = z["weights"]
    if t.shape != (3, LUT_SIZE) or t.dtype.kind != "f" or not np.all((t >= 0) & (t <= 1)):
        raise ValueError("tablo katsayilari gecersiz")
    return np.ascontiguousarray(t, np.float32)


class Core:
    """step(s, k, r) -> temiz goruntu (ortak isik birimi). net: planes -> (dg, ds, dr, gizli) ya da None"""

    def __init__(self, table, net=None):
        self.table, self.net = table, net
        self.tracker = track.Tracker()
        self.reset()

    def reset(self):
        self.mem = self.var = self.hold = self.hid = None
        self.par = noise()
        self.blur, self.soft = 0.0, (0.0, 0.0)     # hafizadaki hareket bulanikligi: piksel, yonuyle (y, x)
        self.base = track.STILL                    # son karenin hafiza izgarasina gore konumu (|kayma| <= 0.5)
        self.sigma = None                          # son goruntunun beklenen gurultusu (VST birimi)
        self.jumped = False                        # bu karede isik aniden degisti mi

    @property
    def speed(self):
        return float(np.hypot(*self.tracker.vel))

    def _start(self, cur):
        self.mem, self.var, self.hold = cur, np.ones_like(cur), np.zeros_like(cur)
        self.hid = np.zeros((HID,) + cur.shape, np.float32)
        self.base = track.STILL

    def _convert(self, k, r):
        """pozlama/kazanc degisti: hafizayi yeni gurultu birimine cevir"""
        k0, r0 = self.par
        lin = unvst(self.mem, k0, r0)
        pos = np.maximum(lin, 0)
        self.var = np.float32(self.var * (k0 * pos + r0 * r0) / (k * pos + r * r))
        self.mem = vst(lin, k, r)

    def _set_blur(self, blur):
        """yon: son belirgin hareketin yonu"""
        way = self.tracker.vel if self.speed > .5 else self.soft
        n = float(np.hypot(*way))
        self.blur, self.soft = blur, (way[0] / n * blur, way[1] / n * blur) if n > 1e-6 else (0.0, 0.0)

    def _align(self, cur, share):
        """kareyi hafizaya oturt; doner: oturtulmus kare, yeni acilan yerler"""
        pose = self.tracker.find(self.mem, cur, self.var, self.base, share, self.soft)
        if pose is None:
            return None, None
        ny, nx, self.base = split(pose)
        moved = track.place(cur, *self.base) if any(abs(v) > 1e-3 for v in self.base) else cur
        fresh = np.zeros(cur.shape, bool)
        if ny or nx:
            fresh = shift_fill(np.zeros_like(cur), ny, nx, np.ones_like(cur)) > 0
            self.mem = shift_fill(self.mem, ny, nx, moved)
            self.var = shift_fill(self.var, ny, nx, np.ones_like(cur))
            self.hold = shift_fill(self.hold, ny, nx, np.zeros_like(cur))
            self.hid = np.stack([shift_fill(h, ny, nx, np.zeros_like(cur)) for h in self.hid])
        return moved, fresh

    def _again(self, cur, share, fresh):
        """ani isik: konum, hafiza eski isiktayken olculdu; yeni isikla bir kez daha (yoksa ilk karede 0.2-0.6 piksel hata)"""
        t = self.tracker
        (vy, vx), jerk, t.vel = t.vel, t.jerk, (0.0, 0.0)
        moved, more = self._align(cur, share)
        t.vel, t.jerk = (vy + t.vel[0], vx + t.vel[1]), jerk
        return moved, fresh | more

    def _match_blur(self, share):
        """kafa durunca keskin kareler, donerken birikmis bulanik hafizayla ugrasmasin: hafizanin guveni dusurulur.
        22 Ara 2026: ani donusten sonraki ilk 0.6 sn'de puan 1.5 kat artti. share: pozlamanin kare suresine orani"""
        now = self.speed * share
        blur = self.blur + max(float(np.mean(self.var / (1 + self.var))), .05) * (now - self.blur)
        gap = blur - now
        if gap > BLUR_MIN:
            self.var = np.maximum(self.var, np.float32(min(1.0, (gap / BLUR_K) ** 2)))
            blur = now + .3 * gap
        self._set_blur(blur)

    def _regrid(self):
        """hafiza izgarasi kameraya gore fazla dondu/olceklendi: bir kez yeniden ornekle"""
        if max(abs(v) for v in self.base[2:]) > TURN_MAX:
            self.mem = track.place(self.mem, *(-v for v in self.base))
            self.base = track.STILL

    def step(self, s, k=None, r=None, share=.8):
        k, r = (k, r) if k else noise()
        cur = vst(s, k, r)
        fresh, self.jumped = None, False
        if self.mem is not None:
            if (k, r) != self.par:
                self._convert(k, r)
            moved, fresh = self._align(cur, share)
        self.par = (k, r)
        if self.mem is None or moved is None:
            self._start(cur)
            moved = cur
            self._set_blur(self.speed * share)
        else:
            self._match_blur(share)
            lit = light_jump(self.mem, moved, self.var, k, r)
            self.jumped = lit is not None
            if self.jumped:
                self.mem, self.var = lit
                moved, fresh = self._again(cur, share, fresh)
            self.mem, moved = match_light(self.mem, moved, self.var, k, r)
        g0 = gate(moved, self.mem, self.var, 2 * r / k, self.speed, wide=self.net is None)
        dg = ds = dr = 0.0
        if self.net is not None:
            dg, ds, dr, self.hid = self.net(moved, self.mem, self.var, g0, self.hold, self.hid)
        out, noise_v, self.mem, self.var, self.hold = fuse(moved, self.mem, self.var, self.hold, g0, dg, ds)
        if fresh is None:                          # ilk kare: tek olcum
            noise_v, self.var, self.hold = np.ones_like(cur), np.ones_like(cur), np.zeros_like(cur)
        elif fresh.any():                          # gecmis ve guncel ornek ayni: tek olcum say
            noise_v[fresh] = self.var[fresh] = 1
            self.hold[fresh] = 0
        sigma = np.sqrt(noise_v)
        out = despeckle(np.float32(out + sigma * np.clip(dr - lut_correction(out, sigma, self.table), -R_MAX, R_MAX)), sigma)
        self.sigma = sigma
        self._regrid()
        return unvst(out, k, r)
