"""Kask takimi. Cekirdek, kablo bandi, arka modul, topuz ve kablolar kafadakiyle AYNI; yalniz dort parca degisir:
kask pedi (TPU), uzun catal, uzun catalin kapagi (TPU), kenar kancalari (on ve arka; uc boy).
Kablo bandi cekirdegin UST yuvasina gecer, kaskin tepesinden arkaya gider; modul 90 derece donuk oturur. Boylece ayni 500 mm kablo yeter.

Ornek kask: kafadan 28 mm disarida duz kabuk, on kenari z = 42. Ped yumusaktir, kanca uc boydur; GERCEK KASKTA DENENMEDI."""
import math
import os
import numpy as np
import manifold3d as mf
from scipy.spatial import cKDTree
import p41 as P
import sdfk as S
import head as HD
import guide as GU
import alin as AL
import bant as BN
import mount as M
import rear as RR

HT = 28.0                                   # kask dis yuzu - kafa
EX = 3.4                                    # ortada pedin ek kalinligi (kask yuzu kafadan duz: kenarlar yaklasir)
DZ = float(os.environ.get("V41_KASK_DZ", 19.0))      # cekirdek kafadakine gore bu kadar yukarida: 19 / 27 / 35 = catal boyu A / B / C (kaskin on kenari ne kadar yuksekse o kadar uzun)
RIM_B, RIM_S = 2.0, 16.0                    # ornek kaskin kenari: arka, yan (z); on kenar kancaya gore: kenar_z()
_c = {}


def skull(x, y, z):
    """kas cikintisi olmayan kafatasi (kask bunu izler)."""
    return HD.cranium(np.asarray(x, np.float64) - HD.OFF[0], np.asarray(y, np.float64) - HD.OFF[1], np.asarray(z, np.float64) - HD.OFF[2])


def dist(p):
    """kask dis yuzune uzaklik (+ disari)."""
    p = np.atleast_2d(np.asarray(p, float))
    return skull(p[:, 0], p[:, 1], p[:, 2]) - HT


def nrm(p, e=0.5):
    p = np.asarray(p, float)
    g = np.array([(dist(p + np.eye(3)[i] * e) - dist(p - np.eye(3)[i] * e))[0] for i in range(3)])
    return g / np.linalg.norm(g)


def surf_x(y, z, d=0.0):
    """kaskin (ofset d) on yuzunun x'i."""
    lo, hi = -121.0, 60.0
    for _ in range(50):
        m = (lo + hi) / 2
        if float(dist([m, y, z])[0]) < d:
            lo = m
        else:
            hi = m
    return (lo + hi) / 2


# ------------------------------------------------------------------ cekirdegin kasktaki yeri
def pose():
    """-> 3x4: cekirdek cercevesi (kafadaki yeri) -> dunya (kaskta)."""
    if "T" not in _c:
        z0 = (P.CO_ZB + P.CO_ZT) / 2
        p0 = np.array([HD.surf_x(0, z0, 0.0), 0, z0])
        p1 = np.array([surf_x(0, z0 + DZ), 0, z0 + DZ])
        n0, n1 = GU.normal(p0), nrm(p1)
        b = math.atan2(n1[2], n1[0]) - math.atan2(n0[2], n0[0])
        c, s = math.cos(b), math.sin(b)
        R = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        _c["T"] = np.c_[R, p1 + EX * n1 - R @ p0]
        _c["beta"] = math.degrees(b)
    return _c["T"]


def tw(p):
    T = pose()
    return np.atleast_2d(np.asarray(p, float)) @ T[:, :3].T + T[:, 3]


def beta():
    pose()
    return _c["beta"]


def xz(z, d):
    """cekirdek icinde (orta duzlem) z yuksekliginde, kafadan d uzakta -> dunyada (x, z)."""
    p = np.array([HD.surf_x(0, z, 0.0), 0, z])
    q = tw(p + d * GU.normal(p))[0]
    return np.array([q[0], q[2]])


def geo():
    if "g" not in _c:
        U = tw([P.PU[0], 0, P.PU[1]])[0]
        _c["g"] = M.Geo(PU=(float(U[0]), float(U[2])), tray=(-27.4, 9.5), lid=(9.4, 9.5), beta=beta(), slim=True, foot=(-13.6, -1.6, 2.7), lip=2.0, apron=False,
                        lid_to_notch=(xz(67.0, 9.0), [xz(61.0, 6.6), xz(56.0, 4.6)], 46.0, 30.0))
    return _c["g"]


# ------------------------------------------------------------------ KASK PEDI
def _extra(Y, Z):
    """cekirdegin taban yuzeyi ile kask arasindaki ek bosluk (yumusak tablo)."""
    if "ex" not in _c:
        from scipy.interpolate import RectBivariateSpline
        y, z = np.linspace(0, 48, 13), np.linspace(28, 80, 14)
        t = np.array([[float(dist(tw([HD.surf_x(a, b, 0.0), a, b]))[0]) for b in z] for a in y])
        _c["ex"] = RectBivariateSpline(y, z, t, kx=3, ky=3)
    Y, Z = np.broadcast_arrays(np.abs(np.asarray(Y, float)), np.asarray(Z, float))
    return _c["ex"].ev(np.clip(Y, 0, 48), np.clip(Z, 28, 80)).astype(np.float32)


def _cz(Y, Z, d):
    """kablonun U donusu: centikten asagi iner, pedin icindeki derin cepte doner, arkadan ust yuvadaki banda cikar."""
    f0 = -_extra(Y, Z) + 1.45                                    # altta 1 mm TPU kalir
    fl = f0 + (P.BND_E0 - 0.2 - f0) * S.sstep(Z, 62.0, 69.0)
    return S.hmax(np.abs(Y) - 9.4, 37.0 - Z, fl - d)


def pad_flat():
    a, y, b, z = AL._unroll()
    Zf = lambda B: np.interp(B, b, z).astype(np.float32)
    Yf = lambda A: (np.sign(A) * np.interp(np.abs(A), a, y)).astype(np.float32)
    g = S.Grid((-56, -28, -0.6), (56, 28, P.CO_D - P.CO_T - P.PAD_D + EX + 1.2), 0.3)
    Y, Z = Yf(g.X), Zf(g.Y)
    ex = np.maximum(_extra(Y, Z), -1.6)
    m = g.mesh(lambda X, Y_, T: AL._pad_f(Y, Z, T + P.PAD_D - ex, T + P.PAD_D, _cz))
    m, _ = S.biggest(m)
    return m


def pad():
    """takili hal, dunya cercevesinde: basilan duz parcanin sarilmis bicimi."""
    return AL.wrap_flat(pad_flat(), lambda Y, Z, T: T + P.PAD_D - np.maximum(_extra(Y, Z), -1.6)).transform(pose())


# ------------------------------------------------------------------ KENAR KANCALARI
HOOK = {"S": 9.0, "M": 19.0, "L": 31.0}                         # agiz acikligi (kask kenarinin kalinligi)
HK_T = {"S": 3.6, "M": 4.2, "L": 5.4}                            # agiz tabaninin eti (agiz buyudukce kalin: egilme gerilmesi ~ayni kalir)
HK_F = 3.6                                                      # on levha
HK_DROP, HK_LIP = 6.0, 11.0                                     # cekirdek altindan kask kenarina inis, ic dudak
INIS = (6.0, 13.0)                                              # iki inis boyu; kenar yuksekligi kenar_z(inis)
STRAP_SLOT = 31.0


def _jhook(th, drop, tb):
    """yan gorunusu J olan kanca (x: kask disina dogru -, z yukari). z = 0: kask kenarinin alti; dis yuz x = 0.
    -> CrossSection (x, z)"""
    t = HK_F
    out = [(-t, drop), (-t, -tb), (th + t * 0.72, -tb), (th + t * 0.72, HK_LIP), (th, HK_LIP - 0.0), (th, 0), (0, 0), (0, drop)]
    c = mf.CrossSection([[(x, z) for x, z in out]])
    if c.area() <= 0:
        c = mf.CrossSection([[(x, z) for x, z in out][::-1]])
    return c.offset(-0.9, mf.JoinType.Round, 2.0, 32).offset(0.9, mf.JoinType.Round, 2.0, 32)


def _prism_y(cs, y0, y1):
    """x-z kesitini y boyunca cek."""
    m = mf.Manifold.extrude(cs, y1 - y0)
    M_ = np.array([[1, 0, 0, 0], [0, 0, 1, y0], [0, 1, 0, 0]], float)
    t = m.to_mesh()
    v = np.asarray(t.vert_properties)[:, :3]
    q = np.c_[v[:, 0], v[:, 2] + y0, v[:, 1]]
    r = mf.Manifold(mf.Mesh(vert_properties=q.astype(np.float32), tri_verts=np.asarray(t.tri_verts)[:, ::-1].astype(np.uint32)))
    return r if r.volume() > 0 else mf.Manifold(mf.Mesh(vert_properties=q.astype(np.float32), tri_verts=np.asarray(t.tri_verts).astype(np.uint32)))


def _yuz(drop):
    """ornek kaskin on yuzu, cekirdek cercevesinde (x): kenarin biraz ustunde + 0.6 mm bosluk."""
    T = pose()
    z = 50.0 + (DZ - 19.0) - drop * 0.5
    q = T[:, :3].T @ (np.array([surf_x(0, z) + 0.6, 0.0, z]) - T[:, 3])
    return float(q[0])


def _boyun():
    """on kancanin T ucu yan gorunuste: (s, e) -> (x, z) donusumu + govdenin basladigi yer."""
    p, ss, t, n, _ = BN._mid_path(False)
    i = int(np.argmin(np.abs(ss - 1.0)))
    org, ts, ns = p[i] - t[i] * ss[i], t[i], n[i]
    f = lambda s, e: tuple(org + ts * s + ns * e)
    e0, e1 = P.TE_T0, P.TE_T1 - 0.2
    s1 = P.NE_L + 0.6
    return f, s1, e0, e1, f(s1, (e0 + e1) / 2)[1]


def kenar_z(drop):
    """bu inisli kanca hangi yukseklikteki kask kenarina oturur (goz bebeginden mm, dunya z)."""
    zt = _boyun()[4]
    return float(tw([_yuz(drop) - 8.0, 0.0, zt - drop])[0][2])


def front_hook(size="M", drop=None):
    """on kanca: T ucu cekirdegin ALT yuvasina girer; J ucu kaskin on kenarini kavrar. Cekirdek cercevesinde.
    T kati malzemede oldugu icin boncuksuz ve 0.2 mm bol."""
    f, s1, e0, e1, zt = _boyun()
    k = P.TE_K
    u = lambda uu, e: uu - k * (e - P.TE_E0)
    L = P.TE_L - 0.2
    ear = [f(u(0, e0), e0), f(u(L, e0), e0), f(u(L, e1), e1), f(u(0, e1), e1)]
    nk = [f(u(0.2, e0), e0), f(s1 + 2, e0), f(s1 + 2, e1), f(u(0.2, e1), e1)]
    poly = lambda q: mf.CrossSection([q]) if mf.CrossSection([q]).area() > 0 else mf.CrossSection([q[::-1]])
    m = _prism_y(poly(ear), -P.TE_HW + 0.2, P.TE_HW - 0.2) + _prism_y(poly(nk), -P.NE_HW + 0.1, P.NE_HW - 0.1)
    # govde: cekirdegin altindan kaskin kenarina; J kask yuzeyinin yonunde. Boyun ile on levha arasi dolu (kisa iniste ince boyun kalmasin)
    th, tb = HOOK[size], HK_T[size]
    dr = drop or HK_DROP
    x_face = _yuz(dr)                                          # kask yuzu (cekirdek cercevesinde), 0.6 mm bosluk
    j = _jhook(th, dr + 3.0, tb).mirror((1, 0)).translate((x_face, zt - dr))
    body = j ^ mf.CrossSection([[(-200, -200), (200, -200), (200, zt - 1.6), (x_face - th * 0.5, zt - 1.6), (x_face - th * 0.5, 200), (-200, 200)]])      # yalniz on levha kirpilir; ic dudak tam boy
    q0, q1 = f(s1, e0 + 0.2), f(s1, e1)
    kama = mf.CrossSection.hull_points([q0, q1, (q1[0] - 0.4, zt - 2.6), (x_face, zt - 1.6), (x_face, zt - dr - tb + 1.0), (x_face + HK_F, zt - dr - tb + 1.0)])
    q = body + kama
    b = _prism_y(q.offset(1.2, mf.JoinType.Round, 2.0, 32).offset(-1.2, mf.JoinType.Round, 2.0, 32), -P.TE_HW + 0.2, P.TE_HW - 0.2) ^ (S.m_box(-300, 300, -60, 60, -300, zt) + S.m_box(-300, x_face - th * 0.5, -60, 60, -300, 300))
    w, zb, c = P.TE_HW - 0.2, zt - dr - tb, min(4.5, tb - 0.7)                                                                 # alt koseler 45 derece kesik (yan yatik basilir: desteksiz)
    return m + (b ^ S.m_prism([(-w, zb + c), (-w + c, zb), (w - c, zb), (w, zb + c), (w, zt + 12), (-w, zt + 12)], "x", -300, 300))


def strap_hook(size="M"):
    """arka kanca: 30 mm lastik kayisin ucunda; J ucu kaskin arka kenarini kavrar. Yerel: x icerisi, z yukari."""
    th = HOOK[size]
    w = STRAP_SLOT / 2 + 4.0
    m = _prism_y(_jhook(th, 26.0, HK_T[size]), -w, w)
    c, zb, zu = 5.0, -HK_T[size], 26.0                                # koseler 45 derece kesik
    b = min(5.0, HK_T[size] - 0.7)                              # altta agiz tabani tablaya degsin
    m = m ^ S.m_prism([(-w, zb + b), (-w + b, zb), (w - b, zb), (w, zb + b), (w, zu - c), (w - c, zu), (-w + c, zu), (-w, zu - c)], "x", -60, 90)
    # iki yarik: kayis girer, doner, kendine tutunur
    for z in (13.0, 19.6):
        m = m - S.m_box(-10, 5, -STRAP_SLOT / 2, STRAP_SLOT / 2, z - 1.25, z + 1.25)
    return m


# ------------------------------------------------------------------ KABLO BANDI VE MODUL KASKTA
def crown(d=0.8, step=1.0):
    """orta duzlemde kaskin on yuzunden tepeden arkaya giden egri (ofset d): p (N,3), t, n, s"""
    k = ("crown", d)
    if k not in _c:
        c = np.array([-121.0, 0.0, 28.0])
        q = []
        for a in np.arange(12.0, 215.0, 0.25):
            v = np.array([math.cos(math.radians(a)), 0, math.sin(math.radians(a))])
            lo, hi = 40.0, 260.0
            for _ in range(40):
                m = (lo + hi) / 2
                if float(dist(c + m * v)[0]) < d:
                    lo = m
                else:
                    hi = m
            q.append(c + lo * v)
        q = np.array(q)
        ss = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        sn = np.arange(0, ss[-1], step)
        p = np.c_[[np.interp(sn, ss, q[:, i]) for i in range(3)]].T
        t = np.gradient(p, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        n = np.c_[t[:, 2], np.zeros(len(t)), -t[:, 0]]
        _c[k] = (p, t, n, sn)
    return _c[k]


def _start():
    """bandin T'den sonra kask yuzeyine inisi -> noktalar (s = -4'ten), kask egrisindeki devam indeksi"""
    pm, ss, tm, nm, _ = BN._mid_path(True)
    k = (ss >= -4) & (ss <= P.NE_L + 1.0)
    a = tw(np.c_[pm[k][:, 0], np.zeros(k.sum()), pm[k][:, 1]])
    p, t, n, sn = crown()
    j = int(np.argmin(np.linalg.norm(p - a[-1], axis=1))) + 26
    ta = (a[-1] - a[-3]) / np.linalg.norm(a[-1] - a[-3])
    u = np.linspace(0, 1, 40)[1:-1, None]
    L = np.linalg.norm(p[j] - a[-1])
    h = (2 * u ** 3 - 3 * u ** 2 + 1) * a[-1] + (u ** 3 - 2 * u ** 2 + u) * L * ta + (-2 * u ** 3 + 3 * u ** 2) * p[j] + (u ** 3 - u ** 2) * L * t[j]
    return np.vstack([a, h]), j


def module_T(lc, gap):
    """modulun yerel cercevesi -> dunya: merkezi kask egrisinin lc noktasinda, taban kasktan gap uzakta."""
    p, t, n, sn = crown(0.0)
    i = int(np.argmin(np.abs(sn - lc)))
    z, x = n[i], t[i]
    y = np.cross(z, x)
    o = p[i] + z * gap
    R = np.c_[x, y, z]
    return np.c_[R, o - R @ np.array([0, P.RM_YC, 0.0])]          # agiz ekseni orta duzlemde


def _gap_for(lc):
    """yastiklar en cok 1.8 mm ezilecek bicimde tabanin kasktan yuksekligi."""
    if "cu" not in _c:
        _c["cu"] = np.vstack([np.asarray(RR.cushion(k).to_mesh().vert_properties)[::7, :3] for k in ("yastik_sol_ust", "yastik_sol_alt", "yastik_sag_ust", "yastik_sag_alt")]).astype(float)
        _c["ba"] = np.asarray(RR.base().to_mesh().vert_properties)[::5, :3].astype(float)
    lo, hi = 0.0, 30.0
    for _ in range(16):
        m = (lo + hi) / 2
        T = module_T(lc, m)
        if dist(_c["cu"] @ T[:, :3].T + T[:, 3]).min() > -1.8 and dist(_c["ba"] @ T[:, :3].T + T[:, 3]).min() > 1.0:
            hi = m
        else:
            lo = m
    return hi


def _band_line(T):
    """modulun yeri T iken bandin ic yuz cizgisi (s = -4'ten baslar) -> (noktalar, s, taban kenarindaki s)"""
    a, j = _start()
    loc = lambda u, w: T[:, :3] @ np.array([-(u * P.RM_C + w * P.RM_S), P.RM_YC, -u * P.RM_S + w * P.RM_C]) + T[:, 3]
    p, t, n, sn = crown()
    Pe, tail = loc(64.5, 0.0), loc(46.0, 0.0)
    # kasktan teget ayrilir, modulun tabanina paralel girer (yumusak S)
    i = int(np.argmin(np.abs(sn - sn[int(np.argmin(np.linalg.norm(p - Pe, axis=1)))] + 34.0)))
    te = (tail - Pe) / np.linalg.norm(tail - Pe)
    u = np.linspace(0, 1, 60)[1:, None]
    L = 1.05 * np.linalg.norm(Pe - p[i])
    h = (2 * u ** 3 - 3 * u ** 2 + 1) * p[i] + (u ** 3 - 2 * u ** 2 + u) * L * t[i] + (-2 * u ** 3 + 3 * u ** 2) * Pe + (u ** 3 - u ** 2) * L * te
    pts = np.vstack([a, p[j:i], h, [tail]])
    ss = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))] - 4.0
    q = np.arange(-4.0, ss[-1], BN.DS)
    r = np.c_[[np.interp(q, ss, pts[:, k]) for k in range(3)]].T
    ker = np.ones(9) / 9
    rs = np.c_[[np.convolve(np.pad(r[:, k], 4, mode="edge"), ker, "valid") for k in range(3)]].T
    rs[:20], rs[-5:] = r[:20], r[-5:]
    q = np.r_[0, np.cumsum(np.linalg.norm(np.diff(rs, axis=0), axis=1))] - 4.0
    B0, B1 = loc(RR.EDGE_U, 0.0), loc(RR.EDGE_U - 1, 0.0)
    f = (rs - B0) @ (B1 - B0)
    k = int(np.argmin(np.abs(f) + (q < 120) * 99))
    k = min(max(k, 1), len(q) - 2)
    se = float(np.interp(0.0, f[k - 1:k + 2], q[k - 1:k + 2]))
    return rs, q, se


def module_pose():
    """bandin ayaklari pimlere tam gelecek bicimde modulun yeri. -> 3x4"""
    if "M" not in _c:
        lo, hi = 230.0, 340.0
        for _ in range(14):
            m = (lo + hi) / 2
            T = module_T(m, _gap_for(m))
            if _band_line(T)[2] < BN.lens()[0]:
                lo = m
            else:
                hi = m
        _c["M"], _c["lc"] = T, m
    return _c["M"]


def band_path():
    """BN.path(2): kablo bandinin kasktaki yolu."""
    if 2 not in BN._c:
        rs, q, se = _band_line(module_pose())
        tt = BN._unit(np.gradient(rs, axis=0))
        nn = np.c_[-tt[:, 2], np.zeros(len(tt)), tt[:, 0]]
        nn *= np.sign((nn * np.c_[rs[:, 0] + 121.0, 0 * rs[:, 0], rs[:, 2] - 28.0]).sum(1))[:, None]
        BN._c[2] = {"p": rs, "t": tt, "n": nn, "w": np.tile([0, -1.0, 0], (len(rs), 1)), "s": q, "edge": se, "tree": cKDTree(rs)}
    return BN._c[2]


def band():
    band_path()
    return S.biggest(BN.warp(BN.flat(BN.band_sdf, -2.5, BN.lens()[2] + 0.5), 2))[0]


def cover():
    band_path()
    return S.biggest(BN.warp(BN.cover_flat(), 2))[0]


# ------------------------------------------------------------------ KABLOLAR KASKTA
def _bay(u, v, w):
    T = module_pose()
    return T[:, :3] @ np.array([-(u * P.RM_C + w * P.RM_S), v, -u * P.RM_S + w * P.RM_C]) + T[:, 3]


def _loop(o0, o1, n=24):
    g = geo()
    ln = M.flap_line(n, g)
    t = np.gradient(ln, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    nr = np.c_[t[:, 1], -t[:, 0]]
    k = len(ln) // 2
    c = np.array([12.0, 80.0])
    if np.linalg.norm(ln[k] + nr[k] - c) > np.linalg.norm(ln[k] - c):
        nr = -nr
    q = ln + nr * np.linspace(o0, o1, len(ln))[:, None]
    return [np.array([x, 0.0, z]) for x, z in q]


def _cp(z, d):
    q = xz(z, d)
    return np.array([q[0], 0.0, q[1]])


def _uturn(d0, d1, z1, r_z=None):
    """cekirdekte asagi inip geri cikan U: d0'da iner, z1'de doner, d1'den cikar."""
    r = (d0 - d1) / 2
    a = np.radians(np.linspace(0, 180, 9))
    return [_cp(52.0, d0), _cp(z1 + r, d0)] + [_cp(z1 + r - r * math.sin(x), (d0 + d1) / 2 + r * math.cos(x)) for x in a[1:-1]] + [_cp(z1 + r, d1), _cp(58.0, d1)]


def ffc(side, ipd=64.0):
    """iki kamera seridinin kasktaki yolu: [(ad, noktalar)]"""
    import cables as CB
    g = geo()
    L = 0 if side > 0 else 1
    ly, lo = 0.35 * L, 0.35 * (1 - L)
    sg = CB.ffc(side, ipd)[:2]
    e = lambda a, b: (lambda q: np.array([q[0], 0.0, q[1]]))(M.ept(a, b, g))
    b = sg[1][1][-1]
    c = [b + np.array([0, 0, CB.KT]), np.array([28.3, 0, 33.95 + 0.77 * L]), np.array([27.0, 0, 34.17 + 0.43 * L]), np.array([18.5, 0, 33.7 + CB.WT + ly]), np.array([15.0 + ly, 0, 39.3]), np.array([15.1 + ly, 0, 44.4]), np.array([16.9 + ly, 0, 47.2]), np.array([18.1 + ly, 0, 49.4]),
         e(13.0, -0.55 + ly), e(g.FL0, -0.55 + ly)]
    sg.append(("kopru -> uzun catal", c))
    e2 = -0.55 + ly
    d = [c[-1]] + _loop(M.LID_TOP - M.FLAP_T / 2 - e2, 0.75 + lo)[1:]
    sg.append(("mafsal ilmegi", d))
    u = [d[-1]] + _uturn(5.0 + 0.55 + lo, 0.55 - lo, 39.6 + lo * 0)
    sg.append(("cekirdekte U", u))
    bp = band_path()
    er = 2.95 + 0.35 * L                                   # bantta seritler disa yakin (kafadakinin tersi)
    k = (bp["s"] > -1.0) & (bp["s"] <= bp["edge"])
    f = [u[-1], _cp(63.5, 1.9 - lo)] + list((bp["p"] + bp["n"] * er)[k][::3])
    sg.append(("kablo bandi (tepeden)", f))
    uf = P.PI_U0 + 56 - 8.5
    t0 = P.PI_SO + 1.6
    wf = CB.wf_in(side, L)
    vs = P.PI_VT - (55.0 if side < 0 else 48.8)
    du = 0.42 * (1 - L)
    h = [f[-1], _bay(60.4, P.RM_YC, er), _bay(54.0 + du, P.RM_YC, wf - 1.0), _bay(52.3 + du, P.RM_YC, wf), _bay(uf, P.RM_YC, wf), _bay(uf, vs - 2.6, wf), _bay(uf, vs, wf - 3.0), _bay(uf, vs, t0 + 1.5)]
    sg.append(("modul ici -> Pi soketi", h))
    return sg


def cable_len(side, ipd=64.0):
    import cables as CB
    sg = ffc(side, ipd)
    return sum(CB.plen(p) for _, p in sg) - sum(CB.bend_save(p) for n, p in sg if not n.startswith("cekirdekte")), [(n, round(CB.plen(p))) for n, p in sg]


def wire_paths(ipd=64.0):
    """tel demetinin kasktaki yolu (kopruden sonrasi): [(ad, noktalar, enine yon, en, kalinlik)]"""
    import cables as CB
    Y = np.array([0, 1.0, 0])
    vy = module_pose()[:, :3] @ np.array([0, 1.0, 0])
    g = geo()
    h = CB.WT / 2
    e = lambda a, b: (lambda q: np.array([q[0], 0.0, q[1]]))(M.ept(a, b, g))
    a = [np.array([CB.FOLD_BX - 1, 0, P.CAB_Z0 + h + 0.05]), np.array([27.0, 0, 32.2 + h]), np.array([18.5, 0, 33.4 + h + 0.1]), np.array([13.9, 0, 38.9]), np.array([13.9, 0, 44.6]), np.array([15.4, 0, 47.4]), np.array([17.05, 0, 49.5]),
         e(13.4, -2.55 + h + 0.02), e(g.FL0, -2.55 + h + 0.02)]
    b = [a[-1]] + _loop(M.LID_TOP - M.FLAP_T / 2 + 2.55 - h - 0.02, 0.75 + 0.35 + 0.2 + h)[1:]
    c = [b[-1]] + _uturn(5.0 + 0.55 + 0.35 + 0.35 + h, -0.72, 37.9)
    bp = band_path()
    k = (bp["s"] > -1.0) & (bp["s"] <= bp["edge"])
    f = [c[-1], _cp(63.5, 0.45)] + list((bp["p"] + bp["n"] * (0.95 + h))[k][::3])
    m = [f[-1], _bay(60.2, -19.0, 1.9), _bay(57.2, -17.0, 6.2), _bay(53.8, -16.6 + P.PI_DV, 10.0), _bay(46.0, -16.75 + P.PI_DV, 10.2), _bay(6.0, -16.75 + P.PI_DV, 10.6), _bay(3.6, -15.9 + P.PI_DV, 15.6)]
    return [("tel_2", a, Y, CB.WIRE_W, CB.WT), ("tel_3", b, Y, CB.WIRE_W, CB.WT), ("tel_4", c, Y, CB.WIRE_W, CB.WT), ("tel_5", f, Y, CB.WIRE_W, CB.WT), ("tel_6", m[:2], vy, 8.0, CB.WT), ("tel_7", m[1:], vy, 5.0, 3.6)]


def cable_solids(ipd=64.0):
    """seritler + teller (kati), kask yolunda: [(ad, kati)]"""
    import cables as CB
    Y = np.array([0, 1.0, 0])
    o = []
    vy = module_pose()[:, :3] @ np.array([0, 1.0, 0])
    xw = _bay(10, 0, 0) - _bay(0, 0, 0)
    for side, nm in ((1, "L"), (-1, "R")):
        for n, m in CB.solids(ipd):
            if n in (f"ffc_{nm}_0", f"ffc_{nm}_1"):
                o.append((n, m))
        for k, (name, pts) in enumerate(ffc(side, ipd)):
            if k < 2:
                continue
            if name.startswith("modul"):                   # pts[4] = Ethernet jakinin ustundeki kat merkezi
                m = CB.modul_seridi(pts[:5], CB.ilmek_noktalari(side, CB.BOY - cable_len(side, ipd)[0], _bay), vy, xw / np.linalg.norm(xw))
            else:
                m = CB.ribbon(pts, Y, CB.FFC_W, CB.FFC_T)
            o.append((f"ffc_{nm}_{k}", m))
    o += [(n, m) for n, m in CB.wire_solids(ipd) if n.startswith(("tel_L", "tel_R"))]
    return o + [(nm, CB.ribbon(q, wd, w, t)) for nm, q, wd, w, t in wire_paths(ipd)]


# ------------------------------------------------------------------ GORSEL: ornek kask, kayislar
def _rim(X, Y):
    """kask kenarinin yuksekligi: onde kancaya oturan yer, yanlarda 16, arkada 2 (kulak uzerinde hafif kavis)."""
    RIM_F = kenar_z(HK_DROP) - 0.4
    a = np.arctan2(np.abs(Y), X + 121.0)
    t = np.clip(a / math.pi, 0, 1)
    return np.interp(t, [0, 0.18, 0.36, 0.55, 0.75, 1.0], [RIM_F, RIM_F - 3, RIM_S + 6, RIM_S, RIM_B + 4, RIM_B]).astype(np.float32)


def helmet_mesh(h=1.6):
    g = S.Grid((-262, -118, -8), (22, 118, 178), h)
    X, Y, Z = np.broadcast_arrays(g.X, g.Y, g.Z)
    d = (skull(X, Y, Z) - HT).astype(np.float32)
    return g.mesh(lambda X_, Y_, Z_: S.smax(np.maximum(d, -d - 19.0), _rim(X, Y) - Z, 5.0), tol=0.05)


def place_module(m):
    return m.transform(module_pose())


def rear_strap(h=0.6):
    """30 mm lastik: modulun (sag) ilmeginden kaskin arka kenarina."""
    p, t, n, sn = crown(0.8)
    T = module_pose()
    e = T[:, :3] @ np.array([58.75 * P.RM_C - 5.4 * P.RM_S, P.RM_YC, -58.75 * P.RM_S - 5.4 * P.RM_C]) + T[:, 3]
    i0 = int(np.argmin(np.linalg.norm(p - e, axis=1))) + 14
    i1 = int(np.argmax((p[:, 2] < RIM_B + 24.0) & (np.arange(len(p)) > i0)))
    q = np.vstack([[e], p[i0:i1]])
    g = S.Grid(np.r_[q.min(0) - 4, ][[0, 1, 2]] - [0, 17, 0], q.max(0) + [4, 21, 4], h)
    from gorsel import _sd_path
    d = _sd_path(g.X, g.Z, q[:, [0, 2]])
    sg = np.sign(float(np.mean(_sd_path(np.array([-420.0]), np.array([60.0]), q[:, [0, 2]]))))
    return g.mesh(lambda X, Y, Z: S.shell_max(np.abs(d * sg - 0.85) - 0.85, np.abs(Y) - 15.0)), p[i1], t[i1], n[i1]


FLAT = {"kask_ped_duz": (pad_flat, "tpu"), "kask_catal_kapak_duz": (lambda: M.fork_lid(flat=True, g=geo()), "tpu")}
PARTS = {"kask_ped": (pad, "tpu"), "kask_catal": (lambda: M.fork(g=geo()), "metal"), "kask_catal_kapak": (lambda: M.fork_lid(g=geo()), "tpu"),
         "kask_kanca_on": (lambda: front_hook("M"), "metal"), "kask_kanca_arka": (lambda: strap_hook("M"), "metal"),
         "kask_bant": (band, "tpu"), "kask_bant_kapak": (cover, "tpu")}

if __name__ == "__main__":
    import time
    g = geo()
    print("cekirdek yatma", round(beta(), 2), "ust mafsal", np.round(g.PU, 1), "catal boyu", round(g.L, 1))
    print("ped ek kalinligi (y=0,20,35,43; z=52.7):", [round(float(_extra(np.array([v]), np.array([52.7]))[0]), 2) for v in (0, 20, 35, 43)])
    T = module_pose()
    print("modul merkezi", np.round(T[:, :3] @ np.array([0, P.RM_YC, 0]) + T[:, 3], 1), "egri uzerinde", round(_c["lc"], 1), "bant kenari s", round(band_path()["edge"], 1), "hedef", round(BN.lens()[0], 1))
    for k, (f, mat) in {**PARTS, **FLAT}.items():
        t = time.time()
        m = f()
        print(f"{k:22s} {m.volume()/1000:6.2f} cm3 govde {len(m.decompose())} {[round(v,1) for v in m.bounding_box()]} {time.time()-t:.1f}s", flush=True)
