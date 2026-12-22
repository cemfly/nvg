"""Evrensel cekirdek + TPU ped + T uclu baglantilar (kablo bandi, sag kanat, ust baglanti) + kask takimi.

Cekirdek, kafa yuzeyine paralel sig bir tabaktir. Dort kenarinda ayni yuva (soket) vardir: sol, sag, ust, alt.
Bantlarin T biciminde uclari yuvaya kafa tarafindan konur; ped takilinca cikamaz. Kablo ust centikten tabagin icine
girer, pedin arkasinda katlanir ve kablo bandinin ic yuzundeki oluktan arka module gider: disaridan hic gorunmez."""
import math
import numpy as np
import manifold3d as mf
import p41 as P
import sdfk as S
import head as HD
import guide as GU

H = 0.42


def _d(X, Y, Z):
    return HD.head(X, Y, Z, face=False).astype(np.float32)


_pg = {}


def _grid(h, y0=-48, y1=48, z0=28, z1=80, x0=-62, x1=4):
    k = (h, y0, y1, z0, z1, x0, x1)
    if k not in _pg:
        g = S.Grid((x0, y0, z0), (x1, y1, z1), h)
        _pg[k] = (g, np.broadcast_to(_d(g.X, g.Y, g.Z), tuple(g.n)).astype(np.float32))
    return _pg[k]


def outline(Y, Z):
    """onden gorunus konturu: alti duz, ustu hafif kemerli yuvarlak dikdortgen (SDF)."""
    zc, hz = (P.CO_ZB + P.CO_ZT) / 2, (P.CO_ZT - P.CO_ZB) / 2
    arch = 2.2 * (1 - np.clip(np.abs(Y) / 34.0, 0, 1) ** 2) ** 2
    Zs = np.where(Z > zc, zc + (Z - zc) * hz / (hz + arch), Z)
    v = Zs - zc
    r = np.where(Z > zc, P.CO_RT, P.CO_RB).astype(np.float32)
    a, b = np.abs(Y) + P.CO_TAP * (Z - P.GUIDE_Z0) - P.CO_HW + r, np.abs(v) - hz + r
    return np.minimum(np.maximum(a, b), 0) + np.sqrt(np.maximum(a, 0) ** 2 + np.maximum(b, 0) ** 2) - r


def zq(Y, Z):
    """kilavuza dik q koordinati (kablo ekseninden yukari +)."""
    return (Z - GU.z_y(np.abs(Y))).astype(np.float32)


def _pylon2d(X, Z):
    d, t = S.sd_seg2(X, Z, P.PU, (-24.0, 65.5))
    return d - (P.EYE_U + 0.6 * t)


def _notch(Y, Z):
    """ust centik: ustu acik U."""
    w = P.CO_NW + 1.6 * np.clip((Z - P.CO_NZ - 6.0) / 10.0, 0, 1)
    return S.smax(np.abs(Y) - w, P.CO_NZ - Z, 7.0)


def _sockets(Y, Z, g=0.0):
    """dort yuvanin cerceveyi kestigi yerler (d'den bagimsiz kismi)."""
    q = zq(Y, Z)
    side = S.smax(np.abs(q) - P.SO_HW - g, (P.CO_HW - 7.0) - np.abs(Y), 1.0)
    top = S.smax(np.abs(Y) - P.SO_HW - g, (P.CO_ZT - 5.0) - Z, 1.0)
    bot = S.smax(np.abs(Y) - P.SO_HW - g, Z - (P.CO_ZB + 5.0), 1.0)
    return S.hmin(side, top, bot)


WEDGE = 4.2                                                      # ust cercevenin icindeki 45 derece kama: dik baskida tavan desteksiz
GRV_ZT = 66.0                                                    # tik olugu bunun altinda (ust kenarda kama var)


def _wedge_raw(Y, Z):
    arch = 2.2 * (1 - np.clip(np.abs(Y) / 34.0, 0, 1) ** 2) ** 2
    return WEDGE - (P.CO_ZT + arch - P.CO_WR - Z)


def _wedge(Y, Z):
    return np.maximum(_wedge_raw(Y, Z), 0)


GRV_D, GRV_W, GRV_H = 5.7, 0.65, 0.5                             # pedin tik oturdugu oluk: d, yari yukseklik, derinlik


def _shelf(X, ay, Z):
    """indirme dayamasinin rafi (iki yanda): tabaktan ve pilondan cikan 3.2 mm dil; alt yuzu vidaya dik."""
    dx, dz = X - P.PU[0] - P.STOP_Q[0], Z - P.PU[1] - P.STOP_Q[1]
    u = dx * P.STOP_U[0] + dz * P.STOP_U[1]                                               # vida yonu
    r = np.sqrt((X - P.PU[0]) ** 2 + (Z - P.PU[1]) ** 2)
    f = S.smax(S.smax(-u, u - 3.2, 0.8), X - (P.PU[0] - 8.7), 0.8)                        # yalniz gozun arkasinda
    f = S.smax(f, 9.3 - r, 1.2)                                                           # catal gozunun disk payi
    return S.smax(f, S.shell_max(P.ARM_Y[0] - 0.4 - ay, ay - (P.PYL_Y[0] + 1.6)), 1.2)


def _esik(X, Y, Z, d):
    """centigin onundeki esik: alttan bakista ilmegi gizler, centigin alt kenarini kalinlastirir. Alti 45 derece (dik baskida desteksiz)."""
    r = np.sqrt((X - P.PU[0]) ** 2 + (Z - P.PU[1]) ** 2)
    ust = np.minimum(59.6, 58.0 + 0.55 * (X + 21.8))                                      # arkada centigin kenarina iner: kablo keskin koseye degmez
    f = S.smax(S.smax((Z - ust) * 0.88, (X - Z + 73.2) * 0.7071, 0.8), 9.85 - r, 0.8)
    return S.smax(f, S.shell_max(np.abs(Y) - 10.8, P.CO_D - 1.6 - d), 1.2)


def core(h=H):
    g, d = _grid(h)

    def f(X, Y, Z):
        ay = np.abs(Y)
        o = outline(Y, Z)
        n0 = _notch(Y, Z)
        nt = np.maximum(n0, 1.0 - d)                                                          # ust centik
        yaka = P.CO_YK * (1 - S.sstep(n0, 2.0, 9.0)) * (1 - S.sstep(Z, 64.0, 71.0))            # centigin alt koseleri tabagin en zorlanan yeri: orada et 2.8 -> 4.4
        b = S.smax(S.smax(d - P.CO_D - yaka, o, 4.6), P.CO_RIM - d, 2.4)
        # pilonlar
        ym, yh = (P.PYL_Y[0] + P.PYL_Y[1]) / 2, (P.PYL_Y[1] - P.PYL_Y[0]) / 2
        py = S.round_and(_pylon2d(X, Z), np.abs(ay - ym) - yh, 1.6)
        b = S.smin(b, np.maximum(py, P.CO_D - 2.0 - d), 6.0)
        b = S.smax(b, -nt, 1.4)
        r = np.sqrt((X - P.PU[0]) ** 2 + (Z - P.PU[1]) ** 2)
        eye = S.hmax(ay - P.PYL_Y[0], 16.9 - ay, r - 11.4)                                   # catal gozunun yeri
        # tabak: ic bosluk + ped olugu (centigin kenari icte de yuvarlak: serit buradan doner)
        inn = P.CO_D - P.CO_T
        cav = S.hmax(S.smin(d - inn + _wedge(Y, Z), nt, 1.4), o + P.CO_WR)
        cav = S.hmin(cav, S.hmax(np.abs(d - GRV_D) - GRV_W, o + P.CO_WR - GRV_H, Z - GRV_ZT))
        # pilon dibinde ic kaburga: yuk tabaga yayilir
        rb = S.hmax(np.abs(ay - ym) - 1.0, 5.6 - d, np.abs(Z - 63.5) - 8.0)
        cav = S.hmax(cav, S.neg(rb))
        k = S.hmax(b, S.neg(eye))
        k = S.hmin(k, S.hmax(_shelf(X, ay, Z), P.CO_D - 1.2 - d))                             # indirme dayamasinin rafi
        return S.hmax(k, (P.CO_ZB + 0.02) - Z, S.neg(S.hmin(cav, S.hmax(_sockets(Y, Z), d - inn))))
    m = g.mesh(f) + g.mesh(lambda X, Y, Z: _esik(X, Y, Z, d))                                 # + centigin esigi
    m = m ^ S.m_box(-100, 30, -90, 90, P.CO_ZB + 0.25, 100)                      # alt kenar tek duzlem: tablaya tam oturur
    for s in (1, -1):
        y0, y1 = sorted((s * (P.PYL_Y[0] - 1), s * (P.PYL_Y[1] + 1)))
        m = m - S.m_cyl((P.PU[0], y0, P.PU[1]), (P.PU[0], y1, P.PU[1]), P.M5_CLR / 2)
    import bant as BN                                                            # T uclari duz, kafa kavisli: ceplerin tabani T'ye gore duz kesilir
    for t in BN.tee_pockets():
        m = m - t
    m, _ = S.biggest(m)
    return m


_cc = {}


def core_cached():
    if "c" not in _cc:
        _cc["c"] = core()
    return _cc["c"]


# ------------------------------------------------------------------ PED
def cable_zone(Y, Z):
    """tabak icinde kablonun gectigi alan (Y, Z): centik alti + katlama karesi + sola giden kanal."""
    q = zq(Y, Z)
    fold = S.sd_rrect(Y, Z - (P.GUIDE_Z0 - 9.2 + 40) , 9.4, 40.0, 1.5)
    return S.hmin(fold, S.hmax(np.abs(q) - 9.0, -Y, Y - 60))


def _pad_f(Y, Z, d, surf, cz_fn=None):
    """pedin SDF'i. d: tabagin olcusuyle kafa uzakligi, surf: oturulan yuzeye uzaklik (kafada ayni sey)."""
    o = outline(Y, Z)
    inn = P.CO_D - P.CO_T - 0.15
    plug_ = S.hmax(d - inn, d - inn + _wedge_raw(Y, Z), o + P.CO_WR + 0.2)           # tabaga giren kisim
    bead = S.hmax(np.abs(d - GRV_D) - GRV_W + 0.15, o + P.CO_WR - GRV_H + 0.12, Z - GRV_ZT + 0.8, np.abs(Y) - 41.5)      # yan koselerde kirinti kalmasin
    fl = S.hmax(o + 0.5, o + 1.9 - surf, d - (P.CO_RIM - 0.15))                      # cercevenin altina yayilan yumusak kenar, tablada 45 derece pah
    b = S.hmax(S.hmin(plug_, bead, fl), P.PAD_D - surf)
    # kablo ve T uclarinin yeri
    if cz_fn is None:
        fl_ = 4.35 - 1.0 * S.sstep(Y, 11.0, 24.0)                             # kablo, bandin olugundaki derinlige iner (serit pedi ezmesin: 0.3 mm bosluk)
        cz = S.hmax(cable_zone(Y, Z), fl_ - d)
    else:
        cz = cz_fn(Y, Z, d)
    q = zq(Y, Z)
    ay = np.abs(Y)
    tz = [S.hmax(q - P.TE_HW - 0.6, (P.CO_HW - P.CO_WR - P.TE_L - 1.4) - ay), S.hmax(ay - P.TE_HW - 0.6, (P.CO_ZT - P.CO_WR - P.TE_L - 1.6) - Z)]
    if True:                                                                   # alt yuva: kafada tapa, kaskta on kanca
        tz.append(S.hmax(ay - P.TE_HW - 0.6, Z - (P.CO_ZB + P.CO_WR + P.TE_L + 3.6)))
    tz = S.hmax(S.hmin(*tz), (P.BND_E0 - 0.2) - d)
    # pilon kaburgalari
    ym = (P.PYL_Y[0] + P.PYL_Y[1]) / 2
    rb = S.hmax(np.abs(ay - ym) - 1.5, 5.3 - d, np.abs(Z - 63.5) - 8.6)
    return S.hmax(b, S.neg(S.hmin(cz, tz, rb)))


def wrap_flat(m, dfn, edge=2.0):
    """basilan DUZ pedi kafa yuzeyine sar: (a, b, T) -> tabak koordinati (Y, Z, d) -> dunya. dfn(Y, Z, T) -> kafadan uzaklik d."""
    a, y, b, z = _unroll()

    def f(v):
        Y = np.sign(v[:, 0]) * np.interp(np.abs(v[:, 0]), a, y)
        Z = np.interp(v[:, 1], b, z)
        d = np.asarray(dfn(Y, Z, v[:, 2]), float)
        lo, hi = np.full(len(v), -75.0), np.full(len(v), 20.0)
        for _ in range(34):
            m_ = (lo + hi) / 2
            k = HD.head(m_, Y, Z, face=False) < d
            lo, hi = np.where(k, m_, lo), np.where(k, hi, m_)
        return np.c_[(lo + hi) / 2, Y, Z]
    return m.refine_to_length(edge).warp_batch(f)


def pad():
    """takili hal: basilan duz parcanin kafaya sarilmis bicimi."""
    return wrap_flat(pad_flat(), lambda Y, Z, T: T + P.PAD_D)


def _unroll():
    """tabagin ici duzlestirilirken yatay / dikey yay boylari: (a -> Y), (b -> Z), tik olugu derinliginde."""
    if "unroll" not in _cc:
        y = np.arange(0, 47.01, 0.5)
        x = np.array([HD.surf_x(v, 52.7, GRV_D) for v in y])
        a = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
        z = np.arange(28, 80.01, 0.5)
        x = np.array([HD.surf_x(0, v, GRV_D) for v in z])
        b = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(z)))]
        _cc["unroll"] = (a, y, b - np.interp(52.7, z, b), z)
    return _cc["unroll"]


def pad_flat(h=0.3, extra=0.0, cz_fn=None):
    """baski hali: duz levha, tene (ya da kaska) bakan yuz tablada. extra: ek kalinlik (kask pedi)."""
    a, y, b, z = _unroll()
    g = S.Grid((-56, -28, -0.6), (56, 28, P.CO_D - P.CO_T - P.PAD_D + extra + 0.6), h)
    Y = (np.sign(g.X) * np.interp(np.abs(g.X), a, y)).astype(np.float32)
    Z = np.interp(g.Y, b, z).astype(np.float32)
    m = g.mesh(lambda X, Y_, T: _pad_f(Y, Z, T + P.PAD_D - extra, T + P.PAD_D, cz_fn))
    m, _ = S.biggest(m)
    return m


# ------------------------------------------------------------------ T uclu baglantilar (ortak kesit; s boyca, q enine, e kalinlik)
# T'nin uc yuzleri takma yonune paralel olsun diye s, e ile kaydirilir (sp). Ayni T sol, sag, ust ve alt yuvaya girer.
E_BEAD = 2.4                                                    # boncugun ortasi (e)


def sp(s, e):
    return s + P.TE_K * (e - P.TE_E0)


def tee(s, q, e):
    """T uc: yuvaya giren ortak bicim (kulaklar + boncuk). Ucta 0.3 mm boncuk: cercevenin ic olugunda tik diye durur.
    Yuvaya ilk giren kenarlar (e = TE_T1) 0.3 mm pahli."""
    aq, u = np.abs(q), sp(s, e)
    c, r2 = 0.35, 0.7071
    t = S.hmax(aq - P.TE_HW, -u, u - P.TE_L, (u - P.TE_L + aq - 12.9) * r2, P.TE_T0 - e, e - P.TE_T1,
               (e - P.TE_T1 + aq - P.TE_HW + c) * r2, (e - P.TE_T1 + u - P.TE_L + c) * r2, (e - P.TE_T1 - u + c) * r2)
    b = S.hmax(aq - 12.6, 10.9 - aq, 1.5 - u, np.abs(e - E_BEAD) - 0.75, u - P.TE_L - 0.85 + 0.9 * (e - E_BEAD), u - P.TE_L - 0.85 - 0.9 * (e - E_BEAD))
    return S.hmin(t, b)


def neck(s, q, e):
    """T ile govde arasindaki boyun."""
    return S.smax(S.shell_max(np.abs(q) - P.NE_HW, 1.0 - sp(s, e), s - P.NE_L - 4.0, -e), e - P.TE_T1, 0.6)


def with_tee(s, q, e, body):
    """T uc + boyun + govde; boyun govdeye 1 mm kavisle baglanir."""
    return S.hmin(tee(s, q, e), S.smin(neck(s, q, e), body, 1.0))


def pocket(s, q, e, wall=None):
    """T'nin cekirdekteki yeri (0.15-0.3 mm bosluk), duz cercevede -> (kulak, boyun, boncuk olugu).
    wall: cercevenin ic yuzune uzaklik; None ise cagiran kirpar (kulaklar cerceveyi gecmez)."""
    u = sp(s, e)
    w0 = [] if wall is None else [wall]
    w1 = [] if wall is None else [wall - 0.45]
    ear = S.hmax(np.abs(q) - P.TE_HW - 0.45, -1.4 - u, e - P.TE_T1 - 0.3, -e - 1.0, s - 12.0, *w0)
    nk = S.hmax(np.abs(q) - P.SO_HW, -1.4 - u, s - 16.0, e - P.BND_T - 0.15, -e - 1.0)
    gr = S.hmax(np.abs(q) - 13.0, 10.5 - np.abs(q), 1.0 - u, np.abs(e - E_BEAD) - 0.62, s - 12.0, *w1)      # boncugun olugu
    return ear, nk, gr


S_IN = P.CO_HW - P.CO_WR + 0.5 - 0.873 * P.TE_L - 0.486 * P.TE_E0          # bandin ic yuz cizgisinin basladigi |Y| (yan yuvalar)
Z_TOP = P.CO_ZT + 2.2 - P.CO_WR - 1.0 - 0.94 * P.TE_L - 0.343 * P.TE_E0      # ust yuva
Z_BOT = 33.9 + P.TE_L                                                       # alt yuva (asagi dogru): cerceve ici egik yuzlu


def _body(s, q, e, w, s0=P.NE_L, s1=1e3):
    """bandin govdesi: kenarlari yuvarlak yassi serit; basladigi yuz cekirdegin yanina paralel."""
    f = S.smax(np.abs(q) - w, np.abs(e - P.BND_T / 2) - P.BND_T / 2, 2.6)
    f = S.smax(f, s0 - sp(s, e) + 0.09 * np.maximum(np.abs(q) - w + 4.0, 0) ** 2, 1.2)      # koseler yuvarlak
    return S.smax(f, s - s1, 5.0)


def groove(s, q, e, s0, s1):
    """kablo olugu (ic yuze acik) + ic kapagin yan oluklari."""
    g = S.hmax(np.abs(q) - P.BND_GW, e - (P.BND_T - P.BND_SK), s0 - s, s - s1)
    k = S.hmax(np.abs(q) - lip_w(e), e - 1.55, s0 - s, s - s1)
    return S.hmin(g, k)


def lip_w(e):
    """olugun agzi (yari genislik): dudak 45 derece egik, desteksiz basilir; ic kapak buna tik diye oturur."""
    return P.BND_GW - 0.25 + np.clip(e - 0.35, 0, 0.9)


FLAT = {"ped_duz": (pad_flat, "tpu")}
PARTS = {"cekirdek": (core_cached, "metal"), "ped": (pad, "tpu")}
