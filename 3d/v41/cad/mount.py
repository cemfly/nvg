"""U catal + topuz + TPU catal kapagi (dili cekirdegin ust centigine girer). Dunya cercevesi, inik (calisma) konumu.
Cekirdek, ped ve bantlar: alin.py, bant.py."""
import math
import numpy as np
import manifold3d as mf
import p41 as P
import sdfk as S
import head as HD
import guide as GU
import tirtik as TR

H = 0.38


class Geo:
    """catalin geometrisi: alt mafsal P.PL sabit; ust mafsal, tepsi, kapak ve indirme topugu moda gore (kafa / kask)."""

    def __init__(self, PU=P.PU, tray=(10.6, 9.5), lid=(8.1, 9.5), beta=0.0, lid_to_notch=None, slim=False, foot=(-12.6, 4.0, 3.2), lip=5.4, apron=True):
        self.slim = slim
        self.apron = apron                               # alt mafsalin arkasinda kabloyu orten yay (kaskta kanca zaten orter, yer de yok)
        self.lip = lip                                   # kapagin on dudagi: kopru kapaginin ustune uzanan 0.8 mm ince dil (arayi ve kabloyu orter)
        self.foot, self.foot1, self.footw = foot         # baski ayaginin duzlemi (e2), yeri (ust mafsaldan e1), yari boyu
        self.PU = PU
        self.L = math.hypot(PU[0] - P.PL[0], PU[1] - P.PL[1])
        self.E1 = ((PU[0] - P.PL[0]) / self.L, (PU[1] - P.PL[1]) / self.L)
        self.E2 = (self.E1[1], -self.E1[0])
        self.TRAY = (tray[0] if tray[0] > 0 else self.L + tray[0], self.L - tray[1])       # eksi: ust mafsaldan geriye
        self.LID = (lid[0], self.L - lid[1])
        self.beta = beta                                 # cekirdegin y ekseni etrafinda geriye yatikligi (derece): topuk ve dayama vidasi bununla doner
        self.FL0 = self.L - 9.0                          # dilin basladigi e1
        self.notch = lid_to_notch                        # dilin uc noktalari (dunya x, z)

    def core(self, dx, dz):
        """cekirdek cercevesinde PU'ya gore konum -> dunya (x, z)."""
        a = math.radians(self.beta)
        return self.PU[0] + dx * math.cos(a) - dz * math.sin(a), self.PU[1] + dx * math.sin(a) + dz * math.cos(a)


HEAD_G = Geo()


def _fork2d(X, Z, g=HEAD_G):
    """x-z duzleminde kol profili (SDF)."""
    d, t = S.sd_seg2(X, Z, P.PL, g.PU)
    bar = d - (5.0 + 0.8 * t)
    if g.slim:                                                               # dik duran uzun catal: on yuzu kopru kapaginin kosesinden kacar
        e1, e2 = _e(X, Z, g)
    cl = np.sqrt((X - P.PL[0]) ** 2 + (Z - P.PL[1]) ** 2) - P.EYE_L
    cu = np.sqrt((X - g.PU[0]) ** 2 + (Z - g.PU[1]) ** 2) - P.EYE_U
    r = S.smin(S.smin(bar, cl, 9.0), cu, 9.0)
    if g.slim:
        r = S.smax(r, e2 - np.interp(e1, [0, 2.0, 4.6, 10.5, 16.0, 24.0], [9.0, 7.4, 4.5, 4.5, 7.0, 16.0]).astype(np.float32), 1.5)
        r = S.smax(r, -e2 - np.interp(e1 - g.L, [-41.0, -35.5, -27.0, -21.0], [16.0, 3.5, 3.5, 16.0]).astype(np.float32), 4.0)      # arka yuz cekirdegin alt kenarindan kacar
    return r


def _heel(X, Z, g=HEAD_G):
    """dayama kulagi (x-z, SDF): vida ekseni boyunca 8 mm yuksek, 6.6 mm genis blok + baski ayagi."""
    a = math.radians(g.beta)
    dx, dz = X - g.PU[0], Z - g.PU[1]
    cx, cz = dx * math.cos(a) + dz * math.sin(a), -dx * math.sin(a) + dz * math.cos(a)                      # cekirdek cercevesi (PU'ya gore)
    qx, qz = cx - P.STOP_Q[0], cz - P.STOP_Q[1]
    u, v = qx * P.STOP_U[0] + qz * P.STOP_U[1], qx * P.STOP_U[1] - qz * P.STOP_U[0]
    b = S.round_and(np.abs(u + P.STOP_GAP + 4.2) - 4.2, np.abs(v - 0.2) - 3.4, 1.4)
    e1, e2 = _e(X, Z, g)
    f = S.round_and(np.abs(e1 - g.L - g.foot1) - g.footw, np.maximum(g.foot - 1.0 - e2, e2 + 7.0), 1.0)          # ayak: tablaya kadar iner
    return S.smin(b, f, 2.0)


def _e(X, Z, g=HEAD_G):
    """catal yerel koordinatlari: e1 (alttan uste), e2 (ust yuze dogru)."""
    dx, dz = X - P.PL[0], Z - P.PL[1]
    return dx * g.E1[0] + dz * g.E1[1], dx * g.E2[0] + dz * g.E2[1]


def ept(e1, e2, g=HEAD_G):
    return np.array([P.PL[0] + e1 * g.E1[0] + e2 * g.E2[0], P.PL[1] + e1 * g.E1[1] + e2 * g.E2[1]])


LID_E1 = HEAD_G.LID
APR_R, APR_A, APR_HW = 10.2, 64.0, 8.3             # kablo onlugu: yaricap (alt mafsaldan), bittigi aci, yari genislik (kopru kulaklarinin arasi)


def fork(h=H, g=HEAD_G):
    ym, yh = (P.ARM_Y[0] + P.ARM_Y[1]) / 2, (P.ARM_Y[1] - P.ARM_Y[0]) / 2
    x0, x1 = min(P.PL[0], g.PU[0]) - 17, max(P.PL[0], g.PU[0]) + 12
    gr = S.Grid((x0, -28, 28), (x1, 28, g.PU[1] + 11), h)

    def f(X, Y, Z):
        d2 = _fork2d(X, Z, g)
        # gozun arkasinda indirme dayamasinin kulagi (M3 setskur icinden yukari cikar); alt ucu baskida ayaktir
        arms = S.round_and(S.smin(d2, _heel(X, Z, g), 4.0), np.abs(np.abs(Y) - ym) - yh, 2.4)
        e1, e2 = _e(X, Z, g)
        # ara levha: kablonun tepsisi; ustte mafsalin altindan arkaya uzar, ilmegin altini kapatir (M5 baslarina yer birakir)
        mid = -3.5 - 3.3 * S.sstep(e1, g.L - 15.5, g.L - 8.0)
        web = S.shell_max(np.abs(Y) - (P.ARM_Y[0] + 1.0), g.TRAY[0] - e1, e1 - (g.L + 4.6 if g.apron else g.TRAY[1]), (np.abs(e2 - mid) - 0.95) * 0.93)      # kaskta ilmek mafsalin arkasindan iner: uzamaz
        if g.apron:
            # kablo onlugu: ara levhadan asagi, mafsal ekseni etrafinda yay; kopruden cikan demeti arkadan ve alttan orter.
            # Eksen mafsalin kendisi oldugu icin egim ayarinda kopruyle arasi hic degismez.
            r = np.sqrt((X - P.PL[0]) ** 2 + (Z - P.PL[1]) ** 2)
            asagi = np.arctan2(P.PL[1] - Z, P.PL[0] - X)                              # 0 = duz arkaya, + asagi
            ap = S.shell_max(np.abs(r - APR_R) - 0.6, (asagi - math.radians(APR_A)) * APR_R, e2 + 3.2, np.abs(Y) - APR_HW)
            web = S.smin(web, ap, 1.2)
        return S.smin(arms, web, 2.0)
    m = gr.mesh(f)
    # alt mafsal: disaridan M4 dugme bas + konik pul cebi, delik
    U = g.PU
    for s in (1, -1):
        y0, y1 = sorted((s * (P.ARM_Y[0] - 1), s * (P.ARM_Y[1] + 1)))
        m = m - S.m_cyl((P.PL[0], y0, P.PL[1]), (P.PL[0], y1, P.PL[1]), P.M4_CLR / 2)
        y0, y1 = sorted((s * (P.ARM_Y[1] - P.ARM_REC_L), s * (P.ARM_Y[1] + 1)))
        m = m - S.m_cyl((P.PL[0], y0, P.PL[1]), (P.PL[0], y1, P.PL[1]), P.M4_CONE_D / 2 + 0.3)
        # ust mafsal: M5 deligi + ic yuzde alti kose bas cebi
        y0, y1 = sorted((s * (P.ARM_Y[0] - 1), s * (P.ARM_Y[1] + 1)))
        m = m - S.m_cyl((U[0], y0, U[1]), (U[0], y1, U[1]), P.M5_CLR / 2)
        y0, y1 = sorted((s * (P.ARM_Y[0] - 1), s * (P.ARM_Y[0] + P.ARM_HEX_U)))
        m = m - S.m_prism(S.hexagon(P.M5_NUT_AF + 0.3, U[0], U[1], 90), "y", y0, y1)
        # kapak tirnak kanallari
        a, b = 1.55, 2.65
        q = [(g.LID[0] - 0.4, a), (g.LID[1] + 0.4, a), (g.LID[1] + 0.4, b), (g.LID[0] - 0.4, b)]
        y0, y1 = sorted((s * (P.ARM_Y[0] - 0.5), s * (P.ARM_Y[0] + 0.75)))
        m = m - S.m_prism([tuple(ept(e1, e2, g)) for e1, e2 in q], "y", y0, y1)
    # dayama vidalari: M3x12 setskur, iki kulakta; alyan alttan girer. Plastige kendi disini acar (Ø2.6)
    for s in (1, -1):
        c = lambda k: (lambda q: (q[0], s * ym, q[1]))(g.core(P.STOP_Q[0] + k * P.STOP_U[0], P.STOP_Q[1] + k * P.STOP_U[1]))
        m = m - S.m_cyl(c(-24.0), c(3.0), 1.3)
        if g.slim:                                                            # uzun catalda vida ekseni kolun sirtini siyirir: alyan icin duz yarik (bicak gibi kenar kalmaz)
            w = lambda k, v: g.core(P.STOP_Q[0] + k * P.STOP_U[0] + v * P.STOP_U[1], P.STOP_Q[1] + k * P.STOP_U[1] - v * P.STOP_U[0])
            q = [w(-36.0, 1.5), w(-12.6, 1.5), w(-12.6, -14.0), w(-36.0, -14.0)]
            a_ = sum(q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1] for i in range(4))
            m = m - S.m_prism(q if a_ > 0 else q[::-1], "y", *sorted((s * (ym - 2.0), s * (ym + 2.0))))
    # baski ayaklari: iki kulagin alti tek duzlem (sirt ustu basilir)
    e2f = g.foot
    m = m ^ S.m_prism([tuple(ept(a, b, g)) for a, b in ((-60, e2f), (g.L + 60, e2f), (g.L + 60, 60), (-60, 60))], "y", -40, 40)
    m, _ = S.biggest(m)
    return m


FLAP_T, FLAP_HW = 1.1, 10.0


def flap_line(n=60, g=HEAD_G):
    """kapak dilinin orta cizgisi (x, z): catal kapagindan mafsalin ustunden cekirdegin ust centigine, pedin onune iner."""
    p0 = ept(g.FL0, LID_TOP - FLAP_T / 2, g)
    if g.notch is None:
        p1, p2 = np.array([HD.surf_x(0, 61.0, 5.7), 61.0]), np.array([HD.surf_x(0, 57.2, 5.0), 57.2])
        k0, k1 = 52.0, 30.0
        tail = [p2]
    else:
        p1, tail, k0, k1 = g.notch
    p2 = tail[0]
    t0, t1 = np.array(g.E1), (p2 - p1) / np.linalg.norm(p2 - p1)
    t = np.linspace(0, 1, n)[:, None]
    h = (2 * t ** 3 - 3 * t ** 2 + 1) * p0 + (t ** 3 - 2 * t ** 2 + t) * k0 * t0 + (-2 * t ** 3 + 3 * t ** 2) * p1 + (t ** 3 - t ** 2) * k1 * t1
    return np.vstack([h, tail])


def poly_len(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def poly_rmin(p):
    a, b, c = p[:-2], p[1:-1], p[2:]
    A = np.linalg.norm(b - a, axis=1)
    B = np.linalg.norm(c - b, axis=1)
    C = np.linalg.norm(c - a, axis=1)
    cr = np.abs((b - a)[:, 0] * (c - b)[:, 1] - (b - a)[:, 1] * (c - b)[:, 0])
    return float((A * B * C / np.maximum(2 * cr, 1e-9)).min())


def _sd_poly(U, V, pts):
    """2B cok parcali cizgiye mesafe (U, V yayin dizileri)."""
    r = None
    for a, b in zip(pts[:-1], pts[1:]):
        d, _ = S.sd_seg2(U, V, tuple(a), tuple(b))
        r = d if r is None else np.minimum(r, d)
    return r


LID_TOP = 3.55                                      # kapagin ust yuzu (e2); dil bunun devamidir
LIP_T, LIP_HW = 0.8, 8.6                            # on dudak: kalinlik, yari genislik (catal kulaklarinin arasina girer)
LIP_E1 = 7.05                                       # yan dudaklar kopru kulaklarinin ustune kadar uzar (kulak eksenle ayni merkezli: egimde arasi degismez)


def lip_line(g=HEAD_G):
    """on dudagin takili orta cizgisi (x, z): kapagin ucundan cikar, kopru kapaginin dilinin ustune yaslanir."""
    import bridge as BR
    p = ept(g.LID[0] + 0.3, LID_TOP - LIP_T / 2, g)
    d = -np.array(g.E1)
    out, s = [p], 0.0
    while s < g.lip + 0.3 - 1e-6:
        q = out[-1] + d * 0.2
        top = float(BR.Tz(np.array([max(q[0], P.CAP_X0 + 0.6)]))[0]) + LIP_T / 2 + 0.12
        if q[1] < top and q[0] > P.CAP_X0 - 0.9:             # yuzeye degdi: ustunde kayar
            q = np.array([out[-1][0] + 0.2, top])
        out.append(q)
        s += 0.2
    return np.array(out[::2] + [out[-1]])


def _lid_body(Y, e1, e2, g=HEAD_G):
    ay = np.abs(Y)
    a, b = g.LID
    core = S.hmax(ay - 17.35, a - 0.2 - e1, e1 - b - 0.2, 1.65 - e2, e2 - LID_TOP,
                  (ay + e2 - (17.35 + LID_TOP - 0.7)) * 0.7071,                # ust kenarda 0.7 mm pah (tabla kenari)
                  0.0 * e1 - 1.0)
    tng = S.hmax(ay - 18.0, a - e1, e1 - b, np.abs(e2 - 2.1) - 0.42, (ay + e2 - (18.0 + 2.3)) * 0.7071)
    yan = S.hmax(np.abs(e2 - LID_TOP + LIP_T / 2) - LIP_T / 2, LIP_E1 - e1, e1 - a - 1.0, ay - 17.35, (ay + e2 - (17.35 + LID_TOP - 0.7)) * 0.7071)
    if not g.apron:                                                       # kaskta kapak dik durur: ortada kopru kapaginin dili var
        yan = S.hmax(yan, 8.75 - ay)
    return S.hmin(core, tng, yan)


def fork_lid(flat=False, g=HEAD_G):
    """TPU catal kapagi: kollar arasina yaylanarak oturur; ince dili mafsalin ustunden cekirdegin centigine girer.
    flat=True: baski hali (dil duz), yerel cerceve x=e1, y, z=e2."""
    ln = flap_line(g=g)
    L = poly_len(ln)
    if flat:
        gr = S.Grid((g.LID[0] - g.lip - 2, -20, 0.5), (g.FL0 + L + 2, 20, 5), 0.22)

        def f(X, Y, Z):
            b = _lid_body(Y, X, Z, g)
            fl = S.hmax(np.abs(Z - LID_TOP + FLAP_T / 2) - FLAP_T / 2, g.LID[1] - 1.0 - X, S.smax(X - (g.FL0 + L), np.abs(Y) - _flap_w(X - g.FL0), 4.0))
            lp = S.hmax(np.abs(Z - LID_TOP + LIP_T / 2) - LIP_T / 2, X - g.LID[0] - 0.5, S.smax(g.LID[0] - g.lip - X, np.abs(Y) - LIP_HW, 2.5))
            return S.hmin(b, fl, lp)
        return gr.mesh(f)
    lo, hi = np.minimum(ln.min(0), ept(g.LID[0], 1.0, g)) - 6, np.maximum(ln.max(0), ept(g.LID[0], 4.0, g)) + 6
    gr = S.Grid((lo[0], -20, lo[1]), (hi[0], 20, hi[1]), 0.25)
    s_at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ln, axis=0), axis=1))]
    lp_ = lip_line(g)

    def f(X, Y, Z):
        e1, e2 = _e(X, Z, g)
        b = _lid_body(Y, e1, e2, g)
        r, sl = None, None
        for (a, c, s0) in zip(ln[:-1], ln[1:], s_at[:-1]):
            d, t = S.sd_seg2(X, Z, tuple(a), tuple(c))
            q = s0 + t * np.linalg.norm(c - a)
            if r is None:
                r, sl = d, q
            else:
                m = d < r
                r, sl = np.where(m, d, r), np.where(m, q, sl)
        fl = S.hmax(r - FLAP_T / 2, np.abs(Y) - _flap_w(sl))
        lp = S.hmax(_sd_poly(X, Z, lp_) - LIP_T / 2, np.abs(Y) - LIP_HW)
        return S.hmin(b, fl, lp)
    return gr.mesh(f)


def _flap_w(s):
    """dilin yari genisligi: kollar arasinda 16.7; mafsalin ustunde 45 derece daralip 17.8 mm genislikte centige girer."""
    return np.clip(16.65 - np.maximum(np.asarray(s) - 11.0, 0) * 1.0, 8.9, 16.65).astype(np.float32)


def knob():
    """kaldirma topuzu: tacin kardesi - 3 sira kare tirtik; ic yuzde M5 somun cebi. Iki yanda AYNI parca:
    sagda duz somun (gevset - kaldir - sik), solda fiberli somun (surtunme on ayari, bir kez ayarlanir)."""
    y0 = P.KNOB_Y0 + 4.7 - P.KNOB_PKT
    g = S.Grid((-15, -15, -1), (15, 15, P.KNOB_H + 1), 0.25)

    def f(X, Y, Z):
        r = np.sqrt(X ** 2 + Y ** 2)
        d = S.round_and(r - (P.KNOB_R - 1.0), np.abs(Z - P.KNOB_H / 2) - P.KNOB_H / 2, 1.3)
        dish = np.sqrt(X ** 2 + Y ** 2 + (Z - (P.KNOB_H + 48.6)) ** 2) - 50.0
        return S.smax(d, -dish, 1.0)
    m = g.mesh(f)
    m = m + TR.pads(P.KNOB_R - 1.0, 1.0, (2.1, 5.25, 8.4), 22, 2.1, 1.95, 0.35).rotate([0, -90, 0])
    m = m - S.m_prism(S.hexagon(P.M5_NUT_AF + 0.12), "z", -1, P.KNOB_PKT) - S.m_cyl((0, 0, 0), (0, 0, 7.0), P.M5_CLR / 2)
    return m.rotate([90, 0, 0]).translate([P.PU[0], -y0, P.PU[1]])


def knob_left():
    """soldaki topuz: ayni parca, z etrafinda 180 derece donuk (fiberli somun 0.3 mm daha yuksek)."""
    return S.rot_about(knob(), "z", 180, (P.PU[0], 0, 0)).translate([0, 0.3, 0])


def plug():
    """TPU tapa: alt mafsal vidalarini orter (iki adet)."""
    m = S.m_cyl((0, 0, 0), (0, 0, 1.3), P.M4_CONE_D / 2 + 0.42) - S.m_cyl((0, 0, -0.1), (0, 0, 0.5), 2.0)
    return m


def plug_at(side):
    m = plug()
    y = P.ARM_Y[1] - 1.35
    return m.rotate([-90 if side > 0 else 90, 0, 0]).translate([P.PL[0], side * y, P.PL[1]])


FLAT = {"catal_kapak_duz": (lambda: fork_lid(flat=True), "tpu")}
PARTS = {"catal": (fork, "metal"), "catal_kapak": (fork_lid, "tpu"), "topuz": (knob, "metal_dark"), "topuz_sol": (knob_left, "metal_dark"),
         "tapa": (lambda: plug_at(1), "tpu")}

if __name__ == "__main__":
    import time
    for k, (fnc, mat) in PARTS.items():
        t = time.time()
        m = fnc()
        b = [round(v, 1) for v in m.bounding_box()]
        rho = P.TPU_RHO if mat == "tpu" else P.PLA_RHO
        print(f"{k:14s} hacim {m.volume()/1000:6.2f} cm3  dolu {m.volume()*rho:5.1f} g  ucgen {m.num_tri():7d}  govde {len(m.decompose())}  gen {m.genus():3d}  {b}  {time.time()-t:.1f}s")
