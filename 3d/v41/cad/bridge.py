"""Kopru: govde (mentese kulaklari, kablo yatagi, IR yuvasi, catal kulaklari) + ust kapak (tac) + yuz maskesi (TPU) + tac
+ IR tutucu + Faz 1 kor gobegi. Dunya cercevesi. Kablolar ustten serilir, kapak sonra kapanir."""
import math
import numpy as np
import manifold3d as mf
import p41 as P
import sdfk as S
import tube as T
import tirtik as TR

W, Tz, Bz = S.pch(P.BR_X, P.BR_W), S.pch(P.BR_X, P.BR_T), S.pch(P.BR_X, P.BR_B)
H = 0.35
LO, HI = (P.BR_X0 - 3, -29, 23), (P.BR_X1 + 3, 29, 53)


def form(X, Y, Z):
    """koprunun dis formu (kapak + govde birlikte)."""
    up = np.where(Z > P.BR_ZC, Tz(X) - P.BR_ZC, P.BR_ZC - Bz(X)).astype(np.float32)
    n = np.where(Z > P.BR_ZC, np.float32(2.5), np.float32(4.4))
    w = W(X)
    u, v = np.abs(Y) / w + 1e-6, np.abs(Z - P.BR_ZC) / up + 1e-6
    r = np.power(np.power(u, n) + np.power(v, n), 1.0 / n)
    g = np.power(r, 1.0 - n) * np.sqrt((np.power(u, n - 1) / w) ** 2 + (np.power(v, n - 1) / up) ** 2)       # |grad r|: birinci derece gercek uzaklik
    f = np.minimum((r - 1.0) / np.maximum(g, 1e-4), 12.0).astype(np.float32)
    f = S.smax(f, X - P.BR_X1, 5.0)
    f = S.smax(f, P.BR_X0 - X, 4.0)
    # mentese kulaklari (alt yuzden tasan silindirler)
    for s in (1, -1):
        for x0, x1 in ((P.LUG_AX0, P.LUG_AX1), (P.LUG_FX0, P.LUG_FX1 + 5.0)):
            f = S.smin(f, S.sd_cyl_x(X, Y, Z, P.LUG_R, x0, x1, s * P.HY, P.HZ, 0.8), 2.5)
    # catal kulaklari
    for s in (1, -1):
        y0, y1 = sorted((s * P.LUGP_Y[0], s * P.LUGP_Y[1]))
        f = S.smin(f, S.sd_cyl_y(X, Y, Z, P.EYE_L, y0, y1, P.PL[0], P.PL[1], 0.8), 1.5)
    # catal kollarinin gectigi yanlar bos (|y| > 16.4+): goz diskinin supurdugu hacim
    r = np.sqrt((X - P.PL[0]) ** 2 + (Z - P.PL[1]) ** 2)
    f = S.smax(f, -np.maximum(r - (P.EYE_L + 0.85), (P.LUGP_Y[1]) - np.abs(Y)), 1.2)
    return S.smax(f, P.BR_FLAT - Z, 0.8)                      # alt yuz duz: tablaya tam oturur (iki tupun arasinda, gorunmez)


def tube_sdf(X, Y, Z, side, ipd):
    """tupun (kabuk + gobek) SDF'i, dunya cercevesinde, verilen IPD'de."""
    d = math.radians(P.ipd_to_delta(ipd))
    # dunya -> nominal tup: mentese etrafinda geri dondur. sol tupte disa donus = -x ekseni yonunde degil, +y'ye
    dy, dz = side * Y - P.HY, Z - P.HZ
    c, s = math.cos(d), math.sin(d)
    y0 = c * dy + s * dz                                   # disa donusun tersi
    z0 = -s * dy + c * dz
    yl, zl = y0 + P.HY - P.IPD_NOM / 2, z0 + P.HZ           # yerel (ic yan = -y)
    fo = T.outer(np.broadcast_to(X, X.shape), yl, zl)
    fo = np.maximum(np.maximum(fo, X - P.X_HOOD1), P.X_B0 - X)
    kn = np.maximum(np.maximum(T._knuckle(X, yl, zl), P.KN_X0 - X), X - P.KN_X1)
    return S.smin(fo, kn, 6.0)


_ex = {}
NECK_R = 1.8                                # yan agzin ust kose yaricapi


def tube_exclusion(clr=0.7, h=0.45):
    """butun IPD araliginda iki tupun supurdugu hacim + bosluk."""
    if clr not in _ex:
        g = S.Grid(LO, HI, h)

        def f(X, Y, Z):
            return S.hmin(*[tube_sdf(X, Y, Z, s, ipd) - clr for ipd in (58, 61, 64, 67, 70) for s in (1, -1)])
        _ex[clr] = g.mesh(f)
    return _ex[clr]


def _split(X, Y, Z, k=0.0):
    """kapak bolgesi: SDF < 0 -> kapak. Mentese ustunde z=41.7; serit penceresinde etek z=34'e iner;
    arkada catal kulaklari govdede kalir, kapagin yalniz orta dili (|y| < 8.4) uzanir."""
    ay = np.abs(Y)
    # govdenin on blogu: ust arka kosesi R3 yuvarlak; dis cizgi yataydan asagiya tek kavisle akar (k=1: kapak tarafi, donerek kapanma payi)
    # etegin on kenari asagiya dogru 0.3 mm geri suzulur: kapak pim etrafinda donerken govdeye surtmeden iner
    front = S.round_and((P.CAB_X1 + 1.5 - 0.1 * k - 0.07 * k * np.maximum(38.6 - Z, 0)) - X, Z - P.CAPSPLIT_Z, 3.0)
    sill = Z - P.CAB_Z1                                                                 # serit gecidinin esigi
    xe = P.PL[0] + P.EYE_L - 0.1 + 0.2 * k                                              # kulaklarin on yuzu; ust kosede geriye egik
    slope = (X - xe + 0.75 * (Z - P.CAPSPLIT_Z + 1.3)) * 0.8
    ear = S.smax(S.smax(X - xe, slope, 0.8), 8.4 - ay, 0.6)
    mid = np.maximum(X - xe - 0.15, Z - P.CAPSPLIT_Z)                                   # kulaklarin arasi: yalniz kapagin dili
    body_ = np.minimum(np.minimum(front, sill), np.minimum(ear, mid))                   # < 0: govde
    return -body_


def corridor_z(X):
    """arka koridorun tabani: kablo yatagindan (31.0) kulaklarin arasina rampa (33.4)."""
    return P.CAB_Z0 + 2.4 * (1 - S.sstep(X, 17.0, P.CAB_X0 + 0.6))


def _cavity(X, Y, Z):
    """butun ic bosluk (kapak + govde)."""
    fo = form(X, Y, Z)
    ay = np.abs(Y)
    inn = fo + P.WALL
    # kablo yatagi: iki FFC'nin 45 derece katlandigi orta alan
    c1 = S.hmax(P.CAB_X0 + 0.1 - X, X - (P.CAB_X1 + 0.05), P.CAB_Z0 - Z, inn)
    # yan gecit: govde |y| = 19.4'te yuvarlak kenarla biter; tupun boynu disinda durur, serit aradan yukari cikar
    lip = 16.45 + (P.LIP_Y - 16.45) * S.sstep(X, P.CAB_X0 - 2.0, P.CAB_X0 + 0.4)
    c1b = [S.hmax(S.smax(X - (P.CAB_X1 + 1.15), lip - ay, 1.2), Z - P.CAB_Z1),
           S.hmax(X - (P.CAB_X0 - 1.3), 16.45 - ay, P.CAB_Z0 - Z, Z - (P.CAB_Z1 + 3.9)),        # yatagin arka duvarinda sivri kose kalmasin
           S.hmax(X - (P.CAB_X0 + 0.2), 16.45 - ay, P.CAB_Z0 - Z, Z - P.CAB_Z1)]
    # tac kodlayicisi
    c2 = S.hmax(P.CAB_X1 - X, X - 61.3, ay - 7.6, P.ENC_FLOOR - Z, Z - 43.0)
    # arka koridor: demet catal kulaklari arasindan cikar (ustu kapagin dili)
    c4 = S.hmax(P.BR_X0 - 4 - X, X - (P.CAB_X0 + 2), ay - 8.5, corridor_z(X) - Z, Z - (Tz(X) - P.WALL))
    # IR kablosu gecidi
    c5 = S.hmax(58.0 - X, X - 66.0, ay - 4.0, 32.0 - Z, Z - 36.0)
    # kapak ici hafifletme: alti tamamen acik (zar kalmaz), arkada 1.5 mm perde (serit etegiyle ayni hizada)
    c6 = S.hmax(P.CAB_X1 + 1.75 - X, X - 74.0, P.CAPSPLIT_Z - Z, inn)
    return S.hmin(c1, *c1b, c2, c4, c5, c6)


def _both(h=H):
    g = S.Grid(LO, HI, h)
    ex = tube_exclusion()

    def body(X, Y, Z):
        f = form(X, Y, Z)
        f = S.smax(f, -(_split(X, Y, Z) - P.GAP / 2), 2 * P.EDGE)
        # tup boynunun ciktigi yan agiz: kenari yumusak (asil bosluk body() icinde kesin kesilir)
        xm, hx = (P.LUG_AX1 + P.LUG_FX0) / 2, (P.LUG_FX0 - P.LUG_AX1) / 2
        f = S.smax(f, -np.maximum(S.round_and(np.abs(X - xm) - hx, Z - (P.HZ + 1.2), NECK_R), P.HY - np.abs(Y)), 1.3)
        return S.hmax(f, S.neg(_cavity(X, Y, Z)))

    def cap(X, Y, Z):
        f = form(X, Y, Z)
        f = S.smax(f, _split(X, Y, Z, 1.0) + P.GAP / 2, 2 * P.EDGE)
        f = S.smax(f, P.CAP_X0 - X, 1.4)
        return S.hmax(f, S.neg(_cavity(X, Y, Z)))
    return g.mesh(body) - ex, g.mesh(cap) - ex


_pair = {}


def pair(h=H):
    if h not in _pair:
        _pair[h] = _both(h)
    return _pair[h]


def body(h=H):
    m = pair(h)[0]
    # mentese yuvalari: gobek donme boslugu (duz yuzler), M5, somun cebi, bas yuvasi
    for s in (1, -1):
        y = s * P.HY
        m = m - S.m_cyl((P.LUG_AX1, y, P.HZ), (P.LUG_FX0, y, P.HZ), P.KN_R + 1.0)
        m = m - S.m_box(P.LUG_AX1, P.LUG_FX0, y - 4.4, y + 4.4, P.HZ, 44)                  # ustte zar kalmasin: acik, kapak orter
        zt = P.HZ + 1.2                                                                          # tup boynunun ciktigi yan agiz (ust koseleri yuvarlak)
        arc = lambda cx, a0: [(cx + NECK_R * math.cos(math.radians(a0 + t)), zt - NECK_R + NECK_R * math.sin(math.radians(a0 + t))) for t in range(0, 91, 10)]
        m = m - S.m_prism([(P.LUG_AX1, 18), (P.LUG_FX0, 18)] + arc(P.LUG_FX0 - NECK_R, 0) + arc(P.LUG_AX1 + NECK_R, 90), "y", *sorted((y, s * 32)))
        m = m - S.m_cyl((P.LUG_AX0 - 4, y, P.HZ), (P.BR_X1 + 2, y, P.HZ), P.M5_CLR / 2)
        m = m - S.m_prism(S.hexagon(P.M5_NUT_AF + 0.3, y, P.HZ, 0), "x", P.LUG_AX0 - 10.8, P.LUG_AX0 + P.NUT_SEAT)      # somun ustten birakilir, one surulur
        m = m - S.m_cyl((P.BOLT_SEAT, y, P.HZ), (P.BR_X1 + 3, y, P.HZ), P.M5_CONE_D / 2 + 0.2)
        # catal mafsali: M5 deligi + ic yuzde somun cebi
        y0, y1 = sorted((s * (P.LUGP_Y[0] - 1), s * (P.LUGP_Y[1] + 1)))
        m = m - S.m_cyl((P.PL[0], y0, P.PL[1]), (P.PL[0], y1, P.PL[1]), P.M4_CLR / 2)
        y0, y1 = sorted((s * (P.LUGP_Y[0] - 1), s * 13.4))
        m = m - S.m_prism(S.hexagon(P.M4_NUT_AF + 0.3, P.PL[0], P.PL[1], 0), "y", y0, y1)
    # IR yuvasi: onden takilir. x<66.8'de (tutucu bolgesi) yalniz z<41.8 acik: ustunde tacin cukuru var
    m = m - S.m_cyl((P.IR_BORE_X, 0, P.IR_Z), (P.BR_X1 + 3, 0, P.IR_Z), P.IR_OPT_D / 2 + 0.35)
    m = m - (S.m_cyl((63.3, 0, P.IR_Z), (P.IR_BORE_X + 0.1, 0, P.IR_Z), P.IR_RET_R + 0.3) ^ S.m_box(60, 70, -12, 12, 20, 41.8))
    # kapak vidalari (yuz maskesinin arkasinda, x boyunca) M2.5 kendinden kilavuz
    for s in (1, -1):
        c = (s * P.CAPSCREW[0], P.CAPSCREW[1])
        post = S.m_prism([(70.65, 36.0), (75.4, 36.0), (75.4, P.CAPSCREW[1] + 1.2), (74.4, P.CAPSCREW[1] + 3.1), (70.65, P.CAPSCREW[1] + 3.1)], "y", *sorted((s * 11.6, s * 18.2)))      # on ust kose pahli: kulakcik inerken degmez
        env = _env(1.2)
        m = m + (post ^ env)
        m = m - S.m_cyl((66.5, *c), (77, *c), P.M25_PIL / 2)
        # kapagin kulakcigina yer
        m = m - S.m_box(75.42, 78.6, *sorted((s * 11.3, s * 18.5)), P.CAPSCREW[1] - 3.3, 52) - S.m_cyl((78.3, *c), (P.BR_X1 + 4, *c), 2.75)
    m, _ = S.biggest(m)
    return m


_envc = {}


def _env(d):
    if d not in _envc:
        g = S.Grid(LO, HI, 0.45)
        _envc[d] = g.mesh(lambda X, Y, Z: form(X, Y, Z) + d)
    return _envc[d]


def cap(h=H):
    m = pair(h)[1]
    # tac cukuru + panel (ortada kodlayiciya kadar iner; yanlarda mentese kulaklarinin ustunde kalir)
    m = m - S.m_cyl((P.CROWN_X, 0, P.CROWN_PAN_Z), (P.CROWN_X, 0, 60), P.CROWN_R + 1.3)
    zf = P.CROWN_PAN_Z - P.CROWN_PAN_T
    pan = S.m_cyl((P.CROWN_X, 0, 41.95), (P.CROWN_X, 0, P.CROWN_PAN_Z), P.CROWN_R + 3.0)
    pan = pan + (S.m_cyl((P.CROWN_X, 0, zf), (P.CROWN_X, 0, P.CROWN_PAN_Z), P.CROWN_R + 3.0) ^ S.m_box(P.CAB_X1 + 0.7, 59.7, -7.2, 7.2, 30, 50))
    # cukurun duvari: tabani dis kabuga baglar (yuk buradan gecer), kapagin icini gizler
    r0 = P.CROWN_R + 1.3
    cup = S.m_cyl((P.CROWN_X, 0, 41.95), (P.CROWN_X, 0, 60), r0 + 1.4) - S.m_cyl((P.CROWN_X, 0, P.CROWN_PAN_Z), (P.CROWN_X, 0, 61), r0)
    m = m + ((pan + cup) ^ _env(0.0))
    m = m - S.m_cyl((P.CROWN_X, 0, 30), (P.CROWN_X, 0, 60), P.ENC_BUSH_D / 2 + 0.2)
    # kodlayici donmesin: govdeyi saran iki kucuk nervur
    for s in (1, -1):
        y0, y1 = sorted((s * (P.ENC_W / 2 + 0.2), s * 7.3))
        m = m + S.m_box(P.CROWN_X - 4.5, P.CROWN_X + 4.5, y0, y1, zf - 3.2, zf + 0.5)
    # IR lens yeri
    m = m - S.m_cyl((P.IR_BORE_X, 0, P.IR_Z), (P.BR_X1 + 3, 0, P.IR_Z), P.IR_OPT_D / 2 + 0.35)
    # govdedeki vida ayaklarina yer
    for s in (1, -1):
        m = m - S.m_box(70.3, 75.7, *sorted((s * 11.3, s * 18.5)), 40, P.CAPSCREW[1] + 3.4)
    # on kulakciklar: vida (x yonunde) kapaktan gecip govde diregine girer
    for s in (1, -1):
        c = (s * P.CAPSCREW[0], P.CAPSCREW[1])
        tab = S.m_box(75.7, 78.3, *sorted((s * 11.6, s * 18.2)), P.CAPSCREW[1] - 3.0, 50)
        m = m + (tab ^ _env(0.6))
        m = m - S.m_cyl((66, *c), (78.35, *c), P.M25_CLR / 2)
        m = m - S.m_cyl((78.3, *c), (P.BR_X1 + 4, *c), 2.75)
        # dik mil somun / bas yuvasi ile cakismasin
        m = m - S.m_cyl((P.BOLT_SEAT - 1, s * P.HY, P.HZ), (P.BR_X1 + 3, s * P.HY, P.HZ), P.M5_CONE_D / 2 + 0.2)
    m = m - S.m_box(46.95, 50.5, -24.2, 24.2, 40.4, 41.93)                      # ic perdenin 0.1-0.35 mm'lik bicak agzi: kut baslasin
    # arka pimler: orta dilin yanlarindan kulaklarin ic yuzundeki yatay oluga girer; kapak one kalkik takilir,
    # pimler etrafinda asagi doner, onden iki vida kilitler (arka uc kalkamaz)
    for s in (1, -1):
        y0, y1 = sorted((s * 6.4, s * 8.1))
        m = m + (S.m_box(P.PIN_X - 2.6, P.PIN_X + 6.5, y0, y1, 41.2, 46.5) ^ _env(0.5))
        m = m + S.m_cyl((P.PIN_X, s * 7.0, P.PIN_Z), (P.PIN_X, s * 9.7, P.PIN_Z), 1.0)
    m, _ = S.biggest(m)
    return m


def hook_pockets(m):
    """kapak pimlerinin olugu: kulaklarin ic yuzunde, one (kablo yatagina) acik. Arkada 1.8 mm pay: kapak inerken geri kayar."""
    for s in (1, -1):
        y0, y1 = sorted((s * 8.0, s * 10.0))
        m = m - S.m_cyl((P.PIN_X - 1.8, y0, P.PIN_Z), (P.PIN_X - 1.8, y1, P.PIN_Z), 1.25) - S.m_box(P.PIN_X - 1.8, P.CAB_X0 + 1.5, y0, y1, P.PIN_Z - 1.25, P.PIN_Z + 1.25)
    return m


def visor():
    """TPU yuz maskesi: on yuzu kaplar, IR lensi yerinde tutar, M5 baslari ve kapak vidalarini gizler."""
    g = S.Grid((P.BR_X1 - 8, -28, 25), (P.BR_X1 + 5, 28, 51), 0.3)

    def f(X, Y, Z):
        # kopru formunu 1.9 mm one tasi, icine 1.5 mm cek
        fo = form(np.minimum(X, P.BR_X1 - 6.0), Y, Z) + 1.3
        fr = S.smax(fo, X - (P.BR_X1 + 1.9), 2.6)
        return S.hmax(fr, (P.BR_X1 + 0.15) - X)
    m = g.mesh(f)
    m = m - S.m_cyl((P.BR_X1 - 3, 0, P.IR_Z), (P.BR_X1 + 5, 0, P.IR_Z), P.IR_OPT_D / 2 - 1.2)
    for s in (1, -1):                                                   # M5 bas yuvalarina giren iki tapa
        c = (s * P.HY, P.HZ)
        m = m + (S.m_cyl((P.BOLT_SEAT + 5.4, *c), (P.BR_X1 + 0.6, *c), P.M5_CONE_D / 2 + 0.28) - S.m_cyl((P.BOLT_SEAT + 5, *c), (P.BR_X1 - 0.4, *c), 3.6))
    m, _ = S.biggest(m)
    return m


def crown():
    """tac: yumusak oluklu disk, ustu hafif cukur; altinda somun ve burc boslugu, D mil deligi (EC11, 15 mm mil)."""
    z0, z1 = P.CROWN_Z0, P.CROWN_TOP
    g = S.Grid((-14, -14, z0 - 1), (14, 14, z1 + 1), 0.22)

    def f(X, Y, Z):
        r = np.sqrt(X ** 2 + Y ** 2)
        d = S.round_and(r - (P.CROWN_R - 0.75), np.abs(Z - (z0 + z1) / 2) - (z1 - z0) / 2, 1.2)
        dish = np.sqrt(X ** 2 + Y ** 2 + (Z - (z1 + 159.6)) ** 2) - 160.0
        return S.smax(d, -dish, 1.0)                      # ici dolu (dolgu %20): gobek kabuga 45 derece tavanla baglanir, baskida havada baslamaz
    m = g.mesh(f)
    zf = P.CROWN_PAN_Z - P.CROWN_PAN_T
    m = m - S.m_cyl((0, 0, z0 - 1), (0, 0, P.CROWN_PAN_Z + 2.7), 7.0) - S.m_cyl((0, 0, P.CROWN_PAN_Z + 2.69), (0, 0, P.CROWN_PAN_Z + 6.4), 7.0, 3.3)      # panel somunu + 45 derece tavan
    m = m - S.m_cyl((0, 0, z0 - 1), (0, 0, P.CROWN_PAN_Z + 5.95), P.ENC_BUSH_D / 2 + 0.3)     # disli burc; D duzu tavan kapandiktan sonra baslar (baskida havada kalmaz)
    sh = S.m_cyl((0, 0, z0), (0, 0, zf + P.ENC_SHAFT_L + 0.2), P.ENC_SHAFT_D / 2 + 0.10) - S.m_box(-5, 5, P.ENC_SHAFT_FLAT - P.ENC_SHAFT_D / 2 + 0.10, 6, 0, 80)
    m = m - sh
    # kare tirtik: 3 sira x 24
    m = m + TR.pads(P.CROWN_R - 0.75, 0.85, (48.1, 51.0, 53.9), 24, 1.75, 1.85, 0.3).rotate([0, -90, 0])
    m = m - S.m_cyl((0, 8.0, z1 - 1.6), (0, 8.0, z1 + 1), 1.0)
    return m.rotate([0, 0, -90]).translate([P.CROWN_X, 0, 0])


def ir_retainer():
    """IR yildiz LED'i TIR lense bastiran takoz: ustu duz kesik halka, 4 ezilme kaburgasi, altta kablo yarigi."""
    x1 = P.IR_X1 - P.IR_OPT_H - 1.6
    r, x0 = P.IR_RET_R, 63.6
    m = S.m_cyl((x0, 0, P.IR_Z), (x1, 0, P.IR_Z), r)
    m = m - S.m_box(x0 - 1, x1 + 1, -2.4, 2.4, P.IR_Z - r - 1, P.IR_Z - 3)
    m = m ^ S.m_box(x0 - 1, x1 + 1, -20, 20, 0, 41.5)
    for a in (-35, -145):
        t = math.radians(a)
        m = m + S.m_cyl((x0 + 0.6, (r - 0.2) * math.cos(t), P.IR_Z + (r - 0.2) * math.sin(t)), (66.6, (r - 0.2) * math.cos(t), P.IR_Z + (r - 0.2) * math.sin(t)), 0.65)
    for y in (6.6, -6.6):
        m = m + S.m_cyl((x0 + 0.6, y, 41.3), (66.6, y, 41.3), 0.65)
    return m


def blank(side=1):
    """Faz 1: bos mentese yuvasina giren kor gobek (ayni M5x30)."""
    m = S.m_cyl((P.KN_X0, side * P.HY, P.HZ), (P.KN_X1, side * P.HY, P.HZ), P.KN_R)
    c = S.m_cyl((P.KN_X0, side * P.HY, P.HZ), (P.KN_X0 + 0.8, side * P.HY, P.HZ), P.KN_R - 0.8, P.KN_R)
    return m - S.m_cyl((P.KN_X0 - 1, side * P.HY, P.HZ), (P.KN_X1 + 1, side * P.HY, P.HZ), P.M5_CLR / 2)


def window_plug(side=1):
    """Faz 1: bos kalan sol kablo penceresini kapatan TPU tapa (yuzeyle bir, iki ezilme kaburgasi)."""
    m = S.m_box(P.CAB_X0 + 0.12, P.CAB_X1 - 0.12, 15.5, 30, P.CAB_Z0 + 0.1, P.CAB_Z1 - 0.1) ^ _env(0.05)
    for x in (P.CAB_X0 + 4, P.CAB_X1 - 4):
        m = m + S.m_box(x - 0.5, x + 0.5, 16.0, 20.0, P.CAB_Z0 - 0.12, P.CAB_Z1 + 0.12)
    return m if side > 0 else S.mirror_y(m)


PARTS = {"kopru_govde": (lambda: hook_pockets(body()), "metal"), "kopru_kapak": (cap, "metal"), "yuz_maske": (visor, "tpu"),
         "tac": (crown, "metal_dark"), "ir_tutucu": (ir_retainer, "metal_dark"), "kor_gobek": (blank, "metal_dark"), "pencere_tapa": (window_plug, "tpu")}

if __name__ == "__main__":
    import time
    for k, (fnc, mat) in PARTS.items():
        t = time.time()
        m = fnc()
        b = [round(v, 1) for v in m.bounding_box()]
        rho = P.TPU_RHO if mat == "tpu" else P.PLA_RHO
        print(f"{k:14s} hacim {m.volume()/1000:6.2f} cm3  dolu {m.volume()*rho:5.1f} g  ucgen {m.num_tri():7d}  govde {len(m.decompose())}  gen {m.genus():3d}  {b}  {time.time()-t:.1f}s")
