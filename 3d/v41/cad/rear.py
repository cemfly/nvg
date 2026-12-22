"""Arka modul: ic sasi (taban) + tek parca dis kabuk + batarya kapagi + 4 TPU yastik + kablo agzi + tapalar.
Yerel cerceve: X sag (arkadan bakista), Y yukari, Z disari (kafadan uzaga). Kullanan kisinin SOLU = -X.
Bolme cercevesi (u, v, w): u ortadan disa, v = Y, w = bolme tabanindan disari."""
import math
import numpy as np
import manifold3d as mf
import p41 as P
import sdfk as S
import head as HD

C, Sg = P.RM_C, P.RM_S
H = 0.4
LO, HI = (-P.RM_W - 2, -P.RM_H - 2, -28), (P.RM_W + 2, P.RM_H + 2, 28)
STRAP_HW = 16.0                             # sag kayis ilmegi yari genisligi
MOUTH_HW = P.BND_W + 0.8                    # sol agiz: kablo bandi yari genisligi + bosluk
LEG_Q = 11.8                                # bandin iki ayaginin ekseni (kablo ekseninden)
POST_U, POST_R, POST_H = 58.8, 1.9, 4.2    # ayaklarin gectigi pimler (bolme u; yaricap; boy)
CUSH_Y = (-13.5, -9.5)                      # alt / ust yastiklarin arasi: kafaya en yakin bolge (y -10..20) artik yastikla kapli
HEAD_GAP = 5.6                              # kafa - taban alti, en dar yerde: orada 5.6 mm yumusak TPU (once 3.2 mm idi ve ciplakti)


def bay(m, side):
    """bolme cercevesindeki cisim -> yerel."""
    M = np.array([[C, 0, Sg, 0], [0, 1, 0, 0], [-Sg, 0, C, 0]], float)
    m = m.transform(M)
    return m if side > 0 else m.mirror([1, 0, 0])


def uw(X, Z):
    ax = np.abs(X)
    return ax * C - Z * Sg, ax * Sg + Z * C


# ------------------------------------------------------------------ dunya konumu
_ox = {}


def _place(ox):
    t = math.radians(P.RM_TILT)
    c, s = math.cos(t), math.sin(t)
    # yerel (X, Y, Z) -> dunya (x, y, z)
    return np.array([[0, s, -c, ox], [-1, 0, 0, 0], [0, c, s, P.RM_ZC]], float)


def origin_x():
    """bant bolgesinde kafa - taban alti = HEAD_GAP olacak bicimde modulun yeri."""
    if "o" in _ox:
        return _ox["o"]
    X, Y = np.meshgrid(np.linspace(-56, 56, 29), np.linspace(P.RM_YREF - 15, P.RM_YREF + 15, 9))
    Z = -np.abs(X) * Sg / C - P.RM_FL / C
    q = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    lo, hi = -300.0, -200.0
    for _ in range(50):
        m = (lo + hi) / 2
        M = _place(m)
        d = HD.at(q @ M[:, :3].T + M[:, 3]).min()
        if d > P.RM_FL * 0 + HEAD_GAP:
            lo = m
        else:
            hi = m
    _ox["o"] = (lo + hi) / 2
    return _ox["o"]


def world(m):
    return m.transform(_place(origin_x()))


def to_world(p):
    M = _place(origin_x())
    return np.atleast_2d(np.asarray(p, float)) @ M[:, :3].T + M[:, 3]


# ------------------------------------------------------------------ dis kabuk
def _panel(X, Y):
    """Pi panelinin kabarikligi 0..1: sinir, tuplerdeki imza egrisi (ustte dik, altta yana suzulur)."""
    t = np.clip((6.0 - Y) / 50.0, 0, 1)
    xb = 5.0 + 46.0 * (t * t * t * (t * (6 * t - 15) + 10))
    dt = 46.0 * 30 * t * t * (1 - t) ** 2 / 50.0
    d = (xb - X) / np.sqrt(1 + dt * dt)
    return S.sstep(d, -1.9, 1.9)


def _top(X, Y, Z, off=0.0):
    h = P.RM_HC + P.RM_UP * _panel(X, Y) - 2.8 * (np.abs(Y) / P.RM_H) ** 4
    R = P.RM_RX
    return np.sqrt(X ** 2 + (Z - h + R) ** 2) - R + np.float32(off)


def _side(X, Y, off=0.0):
    return S.sd_rrect(X, Y, P.RM_W, P.RM_H, P.RM_RC) + np.float32(off)


def _soft_and(d, a, e, n=2.35):
    p, q = np.maximum(d + e, 0), np.maximum(a + e, 0)
    return (p ** n + q ** n) ** (1.0 / n) + np.minimum(np.maximum(d + e, a + e), 0) - e


def rim_z(X, Y=None):
    """kabugun kafa tarafindaki agzi: tek kavis; tabani, bant ilmeklerini ve kablo girisini saklar."""
    return -10.0 - 12.6 * (X / 66.0) ** 2


def outer(X, Y, Z, off=0.0):
    e = 12.0
    return _soft_and(_top(X, Y, Z, off), _side(X, Y, off), max(e - off, 1.0))


BOSS = [(-59.4, 49.0), (-59.4, -49.0), (-22.5, 52.2), (-9.5, -50.2)]      # yerel (X, Y): kabuk vidalari
HOOK_Y = (30.0, -40.5)                                                   # sag kenardaki iki tirnak


def base_z(X, top=True):
    """taban plakasinin ust / alt yuzu (yerel Z)."""
    return (-np.abs(X) * Sg + (0.0 if top else -P.RM_FL)) / C


def shell(h=H):
    g = S.Grid(LO, HI, h)

    def f(X, Y, Z):
        out = outer(X, Y, Z)
        inn = outer(X, Y, Z, P.RM_WALL)
        rim = rim_z(X, Y) - Z
        return S.hmax(S.smax(out, rim, 1.4), S.neg(inn))
    m = g.mesh(f)
    env = g.mesh(lambda X, Y, Z: S.hmax(outer(X, Y, Z, 0.9), rim_z(X) - Z))
    env0 = g.mesh(lambda X, Y, Z: S.hmax(outer(X, Y, Z, 0.4), rim_z(X) + 0.8 - Z))
    # vida ayaklari: kabuktan tabana; en yakin duvara kanatla bagli
    for x, y in BOSS:
        z0 = float(base_z(x)) + P.RM_PAD + 0.05
        sx, sy = (-1 if x < -40 else 0), (1 if y > 0 else -1)
        post = S.m_cyl((x, y, z0), (x, y, 30), 3.9)
        post = post + S.m_box(x - 1.0, x + 1.0, y, y + sy * 9, z0 + 1.5, 30)
        if sx:
            post = post + S.m_box(x, x + sx * 9, y - 1.0, y + 1.0, z0 + 1.5, 30)
        m = m + (post ^ env)
        m = m - S.m_cyl((x, y, z0 - 1), (x, y, z0 + P.INS_M3_L + 1.4), P.INS_M3_D / 2)
    # sag kenar tirnaklari: tabanin altina girer
    for y in HOOK_Y:
        zt = float(base_z(66.0, top=False)) - 0.25
        tk = S.m_prism([(64.6, zt), (68.4, zt), (68.4, zt - 3.4), (66.8, zt - 3.4), (64.6, zt - 1.7)], "y", y - 7, y + 7)
        m = m + (tk ^ env0)
    # izgara: fanin ustunde, capi merkezden disa azalan delikler
    cx, cy = grille_center()
    for x, y, r in grille(cx, cy):
        m = m - S.m_cyl((x, y, 8), (x, y, 32), r, n=20)
    # ust duvar: sicak hava cikisi
    for x in (-52.0, -45.0, -38.0, -31.0, -14.0, -7.0, 0.0):
        m = m - _slotz(x, 1.5, P.RM_H - 6, P.RM_H + 2, float(base_z(x)) + 6.0, 13.5 - 0.10 * abs(x))
    # alt duvar: soguk hava girisi (USB ucunun altinda) ; guc surgusu ve USB-C
    for i in range(4):
        x = -52 + 6.0 * i
        m = m - _slotz(x, 1.5, -P.RM_H - 2, -P.RM_H + 6, float(base_z(x)) + 5.0, 9.0)
    m = (m + (_usb_scoop(P.RM_WALL) ^ g.mesh(lambda X, Y, Z: S.hmax(outer(X, Y, Z), rim_z(X) - Z)))) - _usb_scoop() - _usb_cut()
    m = m - _switch_cut()
    # sol agiz: kablo bandi agiz kenarinin altindan girer; iki kaburga bandin ayaklarini pimlerde tutar
    m = m - mouth_cut()
    m = m + (mouth_lip() ^ env)                              # agzin ic dudagi: kablo disaridan gorunmez
    for q, t in ((LEG_Q + 2.3, 0.9), (-LEG_Q, 1.5)):                             # ustteki dista: teller serit kenarindan buradan dolanir
        v = P.RM_YC + q
        # ic ucu yukarida geri cekik: kabuk sagdan mafsallanarak kapanirken Ethernet / USB govdesine degmez
        rib = bay(S.m_prism([(58.4, 5.15), (61.5, 5.15), (72, 15.6), (72, 30), (62.0, 30), (62.0, 9.6), (59.4, 7.0), (58.4, 7.0)], "y", v - t, v + t), -1)
        m = m + (rib ^ env)
    m, _ = S.biggest(m)
    return m


def _slotz(x, r, y0, y1, z0, z1):
    return mf.Manifold.batch_hull([S.m_cyl((x, y0, z0 + r), (x, y1, z0 + r), r, n=24), S.m_cyl((x, y0, z1 - r), (x, y1, z1 - r), r, n=24)])


def grille_center():
    u, v = P.PI_U0 + 56 - 33.0, P.PI_VT - 33.0
    return -(u * C + 22 * Sg), v


def grille(cx, cy, pitch=4.7):
    out = []
    for i in range(-7, 8):
        for j in range(-7, 8):
            x = cx + (i + 0.5 * (j % 2)) * pitch
            y = cy + j * pitch * math.sqrt(3) / 2
            q = math.hypot((x - cx) / 23.0, (y - cy) / 25.0)
            if q > 1.0:
                continue
            out.append((x, y, 1.75 - 1.0 * q ** 1.6))
    return out


SW_X, SW_Z = -20.0, 2.6                       # guc surgusu (alt duvarda)
USB_U, USB_W = 30.0, 17.6                     # USB-C agzi (batarya bolmesi, bolme koordinati)
USB_DEEP = 3.6                                # sarj yuvasinin duz tabani alt yuzden bu kadar iceride


def _switch_cut():
    """korumali surgu: 9.4 x 4.6 pencere, disaridan 1.0 mm cukur, iki M2 deligi (14 mm arayla)."""
    y0 = -P.RM_H
    m = S.m_box(SW_X - 4.7, SW_X + 4.7, y0 - 3, y0 + 5, SW_Z - 2.3, SW_Z + 2.3)
    for s in (1, -1):
        m = m + S.m_cyl((SW_X + s * 7.0, y0 - 3, SW_Z), (SW_X + s * 7.0, y0 + 5, SW_Z), P.M2_CLR / 2)
        m = m + S.m_cyl((SW_X + s * 7.0, y0 - 0.02, SW_Z), (SW_X + s * 7.0, y0 + 1.0, SW_Z), 2.2, 1.3)
    return m


def usb_center():
    return USB_U * C + USB_W * Sg, -USB_U * Sg + USB_W * C


def _rr_y(hu, hv, r, y0, y1, hu1=None, hv1=None):
    """USB cercevesinde (bolme egimli) y boyunca yuvarlak kose prizma; istenirse agza dogru genisler."""
    x, z = usb_center()
    a = S.m_prism(S.rrect_poly(hu, hv, r), "y", y0, y0 + 0.02) + S.m_prism(S.rrect_poly(hu1 or hu, hv1 or hv, r), "y", y1 - 0.02, y1)
    a = mf.Manifold.batch_hull([a])
    return S.rot_about(a, "y", math.degrees(P.RM_PHI), (0, 0, 0)).translate([x, 0, z])


def _usb_cut(g=0.0):
    """fis penceresi (13.4 x 7.6): govdeli USB-C fisi gecer."""
    return _rr_y(6.7 + g, 3.8 + g, 3.3 + g, -P.RM_H - 3, -P.RM_H + USB_DEEP + 6)


def _usb_scoop(g=0.0, top=None):
    """sarj yuvasinin disa acilan cukuru (g: et payi)."""
    return _rr_y(11.5 + 0.5 * 0 + g, 7.4 + g, 5.0 + g, -P.RM_H - 4 - (0 if top is None else 0), -P.RM_H + USB_DEEP + g, 10.0 + g, 6.0 + g) if False else _rr_y(12.6 + g, 8.6 + g, 5.4 + g, -P.RM_H - 4, -P.RM_H + USB_DEEP + g, 9.6 + g, 5.6 + g)


# ------------------------------------------------------------------ ic sasi (taban)
PI_HOLES = [(3.5, 3.5), (61.5, 3.5), (3.5, 52.5), (61.5, 52.5)]


def pi_uv(bx, by):
    return P.PI_U0 + 56 - by, P.PI_VT - bx


WIRE_V = (36.0, -33.0)                                           # hucre kablosunun ciktigi iki centik
DECK_TNG = (1.8, 4.0)                                            # batarya kapaginin sag dilleri (w0, w1)
DECK_SCREW = [(-1.9, 50.0), (-1.9, -46.8)]                       # batarya kapagi vidalari: bolme (u, v)


EDGE_U = 62.6                                                    # bant bolgesinde taban kenari (bant ve kablo buradan doner)


def _base_outline(X, Y, Z):
    ow, oh = P.RM_W - P.RM_WALL - 0.35, P.RM_H - P.RM_WALL - 0.35
    o = S.sd_rrect(X, Y, ow, oh, P.RM_RC - 2.1)
    u, _ = uw(X, Z)
    y0, y1 = P.RM_YC - MOUTH_HW, P.RM_YC + MOUTH_HW
    cut = S.smax(EDGE_U - u, np.abs(Y - (y0 + y1) / 2) - (y1 - y0) / 2, 3.0)
    cut = np.maximum(cut, X + 40.0)                              # yalniz sol yanda (kablo tarafi)
    return S.smax(o, -cut, 3.0)


def base(h=H):
    ow, oh = P.RM_W - P.RM_WALL - 0.35, P.RM_H - P.RM_WALL - 0.35
    g = S.Grid((-ow - 1, -oh - 1, -24), (ow + 1, oh + 1, 4), h)
    m = g.mesh(lambda X, Y, Z: S.smax(S.shell_max(uw(X, Z)[1], -P.RM_FL - uw(X, Z)[1]), _base_outline(X, Y, Z), 1.1))
    g2 = g.mesh(lambda X, Y, Z: S.hmax(_base_outline(X, Y, Z), -P.RM_FL - uw(X, Z)[1], uw(X, Z)[1] - 3.0))
    above = g.mesh(lambda X, Y, Z: S.hmax(-P.RM_FL + 0.02 - uw(X, Z)[1])) + S.m_box(-20, 20, -oh, oh, 3.0, 25.0)      # taban altinin ustunde kalan hacim
    # Pi ayaklari
    for bx, by in PI_HOLES:
        u, v = pi_uv(bx, by)
        m = m + bay(S.m_cyl((u, v, -0.5), (u, v, P.PI_SO), 3.3) + S.m_cyl((u, v, -0.2), (u, v, 1.2), 4.6, 3.3) + S.m_cyl((u, v, -P.RM_FL - 0.7), (u, v, -0.2), 3.0, 3.6), -1)
    # batarya kutusu duvarlari (ust kenari batarya kapagini tasir)
    u0, u1 = P.CELL_U
    v0, v1 = P.CELL_V
    t = 1.4
    box = S.m_box(u0 - t, u0, v0 - 5.1, v1 + t, -0.4, P.CELL_W) + S.m_box(u1, u1 + t, v0 - 5.1, v1 + 2.9, -0.4, P.CELL_W)      # uc duvarlari batarya kapaginda
    # sag duvarda iki pencere: batarya kapaginin dilleri buraya girer (kapak sag kenarindan kalkamaz)
    for a, b in ((v0 - 1.2, v0), (v1, v1 + 1.2)):
        box = box - S.m_box(u1 - 0.5, u1 + t + 0.5, a - 0.35, b + 0.35, DECK_TNG[0] - 0.6, DECK_TNG[1] + 0.6)
    # tel cikisi: orta duvarda altta ve ustte iki U centik
    for v in WIRE_V:
        box = box - S.m_prism([(v - 6, 5.0), (v - 2, 5.0), (v + 6, 13.0), (v + 6, 40.0), (v - 6, 40.0)], "x", u0 - 3, u0 + 1)      # ust kenari 45 derece: desteksiz
    m = m + (bay(box, 1) ^ _env_in())
    # kapak vidalari icin ayaklar (orta duvarin Pi tarafinda)
    for u, v in DECK_SCREW:
        # altinda duvardan cikan 45 derece kosebent: dik baskida (y yukari) havada baslamaz
        gus = S.m_prism([(u - 2.12, v - 2.12), (u0 - 1.0, v - 2.12 - (u0 - 1.0 - u + 2.12)), (u0 - 0.5, v - 2.12 - (u0 - 1.0 - u + 2.12)), (u0 - 0.5, v), (u, v)], "z", -3.2, P.CELL_W)
        gus = gus ^ S.m_box(-20, 20, P.PI_VT + 0.4 if v > 0 else -99, 99, -9, 40)       # ustte Pi kartinin kosesine yer
        pst = bay(S.m_cyl((u, v, -3.2), (u, v, P.CELL_W), 3.0) + S.m_box(u, u0, v - 2, v + 2, -3.2, P.CELL_W) + gus, 1)
        m = m + (pst ^ above)
        m = m - bay(S.m_cyl((u, v, P.CELL_W - 5.0), (u, v, P.CELL_W + 1), P.INS_M25_D / 2), 1)
    for bx, by in PI_HOLES:
        u, v = pi_uv(bx, by)
        m = m - bay(S.m_cyl((u, v, -0.85), (u, v, P.PI_SO + 1), P.INS_M25_D / 2), -1)
    # kabuk vidalari: alttan havsa
    for x, y in BOSS:
        zb = float(base_z(x))
        pad = S.m_cyl((x, y, zb - 2.6), (x, y, zb + P.RM_PAD), 4.9)
        m = m + (pad ^ g2)
        zt = float(base_z(x, top=False))
        m = m - S.m_csk((x, y, zt + 0.35), (0, 0, 1), P.M3_CLR / 2, 3.3, 9)
    # sag kayis ilmegi (tabanin altinda) + solda kablo bandinin ayaklarina iki pim
    m = m + _loop(1)
    for q in (LEG_Q, -LEG_Q):
        v = P.RM_YC + q
        m = m + bay(S.m_cyl((POST_U, v, -0.5), (POST_U, v, POST_H - 0.6), POST_R) + S.m_cyl((POST_U, v, POST_H - 0.61), (POST_U, v, POST_H), POST_R, POST_R - 0.6)
                    + S.m_cyl((POST_U, v, -0.3), (POST_U, v, 1.0), POST_R + 1.3, POST_R), -1)                       # dipte 45 derece konik: yatay duran pim sarkmadan basilir
    # ilmegin kosebentleri taban plakasinin ustune tasmasin: ustte LiPo hucresi yatar, altinda sivri cikinti kalmamali
    m = m + (_top_loop() - g.mesh(lambda X, Y, Z: S.hmax(-0.35 - uw(X, Z)[1])))
    # yastik raylari
    for s in (1, -1):
        for a, b in RAILS:
            m = m + _rail(s, a, b)
    m = m ^ S.m_box(-90, 90, -oh + 0.3, 90, -60, 60)             # alt kenar tek duzlem: dik baskida taban ve kutu duvarlari tablaya birlikte oturur
    m, _ = S.biggest(m)
    return m


_ei = {}


def _env_in():
    """kabugun ic yuzunden 0.5 mm iceride kalan hacim."""
    if "e" not in _ei:
        g = S.Grid(LO, HI, 0.5)
        _ei["e"] = g.mesh(lambda X, Y, Z: outer(X, Y, Z, P.RM_WALL + 0.5))
    return _ei["e"]


def _loop(s):
    """30 mm bant ilmegi: tabanin altinda dikey cubuk; bant taban ile cubuk arasindan gecer."""
    u0, u1, gp, t = 55.5, 62.0, 4.0, 4.4                 # geri katlanan 1.7 mm'lik iki kat kayis; cubuk 6.5 x 4.4: 40 N'da katmana dik ~6 MPa
    v0, v1 = P.RM_YC - STRAP_HW, P.RM_YC + STRAP_HW
    w1 = -P.RM_FL - gp
    bar = S.m_box(u0, u1, v0 - 3, v1 + 3, w1 - t, w1)
    ends = S.m_box(u0, u1, v0 - 3, v0, w1 - t, -P.RM_FL + 0.3) + S.m_box(u0, u1, v1, v1 + 3, w1 - t, -P.RM_FL + 0.3)
    gus = S.m_prism([(v0 - 3 + 0.01, w1 - t), (v0 - 3 + 0.01, -P.RM_FL + 0.3), (v0 - 3 - (gp + t), -P.RM_FL + 0.3)], "x", u0, u1)      # alt ucun altinda 45 derece: desteksiz basilir
    m = bar + ends + gus
    m = m + S.m_prism([(v1 + 0.01, w1 - 0.5), (v1 + 0.01, w1 + 1.5), (v1 - 1.5, w1), (v1 - 1.5, w1 - 0.5)][::-1], "x", u0, u1)      # ust ucun iki yaninda 45 derece: kisa kopru
    m = m + S.m_prism([(v1 + 0.01, -P.RM_FL - 1.5), (v1 + 0.01, -P.RM_FL + 0.3), (v1 - 1.5, -P.RM_FL + 0.3), (v1 - 1.5, -P.RM_FL)], "x", u0, u1)
    # kenar pahlari (bant kesilmesin)
    for u, sg in ((u0, 1), (u1, -1)):
        m = m - S.m_prism([(u - 0.01 * sg, w1 + 0.01), (u + 0.8 * sg, w1 + 0.01), (u - 0.01 * sg, w1 - 0.8)], "y", v0, v1)
    return bay(m, s)


def _top_loop():
    """tepe kayisi ilmegi: ust kenarda, ortada yatay cubuk (25 mm kayis)."""
    y0, y1, zc = 47.5, 52.0, -7.6
    bar = S.m_box(-17.0, 17.0, y0, y1, zc - 1.2, zc + 1.2)
    e = S.m_box(-17.0, -13.4, y0, y1, zc - 1.2, -4.9) + S.m_box(13.4, 17.0, y0, y1, zc - 1.2, -4.9)
    for a, b in ((-17.0, -13.4), (13.4, 17.0)):                  # uclarin altinda 45 derece kosebent
        e = e + S.m_prism([(y0 + 0.01, zc - 1.2), (y0 + 0.01, -4.0), (y0 - 4.8, -4.0)], "x", a, b)
    return bar + e


RAILS = [(24.0, 47.0), (-49.5, -34.0)]
RAIL_U = 44.5                                # ray temas yerinde degil, araligin genis oldugu yerde: uzerinde >= 5.5 mm TPU


def _rail(s, a, b, g=0.0):
    """mantar kesitli ray: yastik kafa tarafindan bastirilarak gecer (TPU dudaklar esner), cekince cikar."""
    w = -P.RM_FL
    if g == 0:
        pr = [(-1.8, 0.3), (1.8, 0.3), (1.8, -1.4), (2.9, -1.4), (2.9, -2.2), (1.7, -3.2), (-1.7, -3.2), (-2.9, -2.2), (-2.9, -1.4), (-1.8, -1.4)]
    else:                                                       # yastiktaki yuva: agiz 4.3, ic 6.3
        pr = [(-2.5, 0.3), (2.5, 0.3), (2.15, -0.3), (2.15, -1.2), (3.15, -1.2), (3.15, -2.3), (1.9, -3.5), (-1.9, -3.5), (-3.15, -2.3), (-3.15, -1.2), (-2.15, -1.2), (-2.15, -0.3)]
    p = S.m_prism([(RAIL_U + a_, w + b_) for a_, b_ in pr], "y", a, b)
    if g == 0:                                                  # alt ucu 45 derece: dik baskida havada baslamaz
        p = p - S.m_prism([(a - 0.1, w - 0.4), (a - 0.1, w - 5.0), (a + 3.2, w - 5.0), (a + 3.2, w - 3.7)], "x", RAIL_U - 6, RAIL_U + 6)
    return bay(p, s)


# ------------------------------------------------------------------ batarya kapagi (kart plakasi)
def deck():
    u0, u1 = P.CELL_U
    v0, v1 = P.CELL_V
    m = S.m_box(u0 - 1.2, u1 + 0.9, v0 - 1.2, v1 + 1.2, P.CELL_W, P.CELL_W + P.DECK_T)
    # uc duvarlari: hucreyi altta ve ustte kapatir (tabana 0.5 kala biter)
    for a, b in ((v0 - 1.2, v0), (v1, v1 + 1.2)):
        m = m + S.m_box(u0 + 2.6, u1 - 1.6, a, b, 0.9, P.CELL_W + 0.1)
    # sag uclarda diller: kapak egik tutulup diller sag duvarin pencerelerine sokulur, sonra indirilir
    for a, b in ((v0 - 1.2, v0), (v1, v1 + 1.2)):
        m = m + S.m_box(u1 - 2.4, u1 + 1.05, a, b, *DECK_TNG)
    for u, v in DECK_SCREW:
        m = m + S.m_cyl((u, v, P.CELL_W), (u, v, P.CELL_W + P.DECK_T), 2.7) + S.m_box(u, u0, v - 2.7, v + 2.7, P.CELL_W, P.CELL_W + P.DECK_T)      # 2.7: kabuk kapanirken alt vida ayagi yanindan gecer
        m = m - S.m_cyl((u, v, 0), (u, v, 30), P.M25_CLR / 2)
    # kartlar cift tarafli kopuk bantla yapisir: bag deligi YOK (bagin alti hucreye basardi)
    # tel gecisi centikleri (govdedeki U'larla ayni yerde)
    for v in WIRE_V:
        m = m - S.m_box(u0 - 3, u0 + 5.0, v - 6, v + 6, 0, 30)
    m, _ = S.biggest(m)
    return bay(m, 1) ^ _env_in()


# ------------------------------------------------------------------ yastiklar
def cushions():
    """4 TPU yastik (sol/sag x ust/alt): arkasi duz ve raya kayar, onu kafa egrisi."""
    out = {}
    g = S.Grid((0, -P.RM_H, -52), (P.RM_W, P.RM_H, 0), 0.5)
    M = _place(origin_x())
    ow, oh = 55.0, P.RM_H - 4.0
    for s, sn in ((-1, "sol"), (1, "sag")):
        X = s * g.X
        x = M[0, 0] * X + M[0, 1] * g.Y + M[0, 2] * g.Z + M[0, 3]
        y = M[1, 0] * X
        z = M[2, 1] * g.Y + M[2, 2] * g.Z + M[2, 3]
        x, y, z = np.broadcast_arrays(x, y, z)
        dh = HD.head(x, y, z, face=False).astype(np.float32)
        for nm, y0, y1 in (("ust", CUSH_Y[1], oh), ("alt", -oh, CUSH_Y[0])):
            def f(X_, Y, Z):
                u, w = uw(X_, Z)
                edge = S.smax(S.sd_rrect(X_, Y, ow, oh, 12.0), np.maximum(y0 - Y, Y - y1), 8.0)
                body = S.smax(S.smax(edge, 1.2 - X_, 3.0), w + P.RM_FL + 0.15, 1.8)
                lim = rim_z(X_) - 11.0 - Z                       # kenarda en cok 11 mm asagi
                body = S.smax(body, lim, 3.0)
                return S.smax(body, -dh, 2.0)
            m = g.mesh(f)
            a, b = RAILS[0] if nm == "ust" else RAILS[1]
            m = m - _rail(1, a - 0.4, b + 0.4, 0.25)
            if nm == "ust":
                m = m - S.m_box(-1, 18.0, 42.2, 60, -12, 0) - S.m_box(-1, 14.6, 41.0, 60, -60, 0)     # tepe kayisi ilmegi ve kayisin yolu
            m = m - S.m_box(50.4, 60, P.RM_YC - STRAP_HW - 13.0, 0.5, -60, 0)       # yan kayis ilmegi
            for bx, by in PI_HOLES:                              # Pi ayaklarinin altindaki pabuclar
                u, v = pi_uv(bx, by)
                m = m - bay(S.m_cyl((u, v, -P.RM_FL - 1.1), (u, v, 0), 3.7), 1)
            m, _ = S.biggest(m)
            out[f"yastik_{sn}_{nm}"] = m if s > 0 else m.mirror([1, 0, 0])
    return out


_cu = {}


def cushion(n):
    if not _cu:
        _cu.update(cushions())
    return _cu[n]


# ------------------------------------------------------------------ sol agiz
def mouth_cut(g=0.45):
    """kabugun sol kenarinda kablo bandinin gectigi yer: bant + bosluk, kafa tarafina acik."""
    import bant as BN
    c = BN.path(1)
    M = _place(origin_x())
    R, t = M[:, :3], M[:, 3]
    k = (c["s"] > c["edge"] - 34) & (c["s"] < c["edge"] + 2)
    p, n = c["p"][k], c["n"][k]
    o = (p + n * (P.BND_T + g) - t) @ R                               # dis yuz, yerel
    q = [(float(a), float(b)) for a, b in zip(o[:, 0], o[:, 2])][::3]
    q = q + [(q[-1][0], -40.0), (q[0][0], -40.0)]
    a = np.array(q)
    if 0.5 * np.sum(a[:, 0] * np.roll(a[:, 1], -1) - np.roll(a[:, 0], -1) * a[:, 1]) < 0:
        q = q[::-1]
    w = P.BND_W + g
    yc = P.RM_YC
    # bant agza hafif yatik girer: gercek suprulmus hacmi de cikar
    sw = BN.wrap(lambda s, q_, e: S.shell_max(np.abs(q_) - w, e - P.BND_T - g, -e - 5.0), 1, float(c["edge"]) - 34.0, float(c["edge"]) + 2.0, 0.5)
    inv = np.linalg.inv(np.vstack([M, [0, 0, 0, 1.0]]))[:3]
    # kaskta bant agza daha dik girer: dudagin alti onun dis yuzune gore (0.35 mm bosluk) pahli
    kq = [(-72.0, -30.0), (-72.0, -16.3), (-70.7, -15.3), (-69.1, -14.1), (-67.4, -13.0), (-66.0, -12.4), (-66.0, -30.0)]
    return S.m_prism(q, "y", yc - w, yc + w) + S.m_prism(kq, "y", yc - w, yc + w) + sw.transform(inv)


LIP_X0, LIP_X1 = -67.4, -62.2                                   # ic dudagin duvardaki ve ictaki ucu (yerel X)


def mouth_lip(g=0.35):
    """agzin ic dudagi: duvarin hemen icinde bandin dis yuzune ve iki yanina 0.35 mm kalana kadar inen kenar. Kafada ve kaskta bant ayri acida girer:
    ikisinin de gectigi hacim cikarilir. Kabuk bandin ustune kapandigi icin bandin kafa tarafi hep acik birakilir."""
    import bant as BN
    import kask as KK
    KK.band_path()
    yc, w = P.RM_YC, P.BND_W + 0.45
    # (X, v) plani: alt ucu 45 derece (dik baskida duvardan cikarak baslar)
    v0, v1 = yc - w - 1.7, yc + w + 1.9
    pl = [(LIP_X0, v0 - (LIP_X1 - LIP_X0)), (LIP_X1, v0), (LIP_X1, v1), (LIP_X0, v1)]
    m = S.m_prism(pl, "z", -30.0, 0.0)
    # (X, Z) kesiti: ustu duvara dogru egimli; altta yanaklar tabanin 0.45 mm ustunde biter
    zb = lambda x: (0.45 - abs(x) * Sg) / C
    m = m ^ S.m_prism([(LIP_X0, zb(LIP_X0)), (LIP_X1, zb(LIP_X1)), (LIP_X1, -10.0), (LIP_X0, -4.2)], "y", v0 - 8, v1 + 1)
    for side, M in ((1, _place(origin_x())), (2, KK.module_pose())):
        c = BN.path(1) if side == 1 else BN._c[2]
        inv = np.linalg.inv(np.vstack([M, [0, 0, 0, 1.0]]))[:3]
        k = BN.wrap(lambda s, q, e: S.shell_max(np.abs(q) - P.BND_W - g, e - P.BND_T - g, -e - 3.0), side, float(c["edge"]) - 16.0, float(c["edge"]) + 5.0, 0.4).transform(inv)
        m = m - mf.Manifold.batch_boolean([k.translate([0, 0, -0.8 * i]) for i in range(24)], mf.OpType.Add)
    return m


def usb_plug():
    """TPU toz kapagi: sarj cukurunu doldurur, yuzeyle bir kalir; ucundan cekilip acilir."""
    y = -P.RM_H + USB_DEEP
    a = _rr_y(6.62, 3.72, 3.2, y - 0.5, y + 1.4)
    b = (_usb_scoop(-0.15) ^ S.m_box(-90, 90, -P.RM_H + 0.6, y - 0.02, -40, 40))
    g = S.Grid((USB_U - 20, -P.RM_H - 1, -8), (USB_U + 26, -P.RM_H + 6, 26), 0.35)
    env = g.mesh(lambda X, Y, Z: outer(X, Y, Z, 0.25))
    m = a + (b ^ env)
    # gorunen yuz tablada: kabugun kivrildigi kenar 15-35 derece yatik basilirdi (sarkar). Orada yuzeyi izlemek yerine 42 derece pah: hem desteksiz basilir hem tirnak girer.
    N = np.array([-0.3116, 1.11, -0.950])                                          # duz yuzun bittigi cizgi yaklasik (24, 10.9) - (42, 5.0)
    m = m.trim_by_plane(tuple(N / np.linalg.norm(N)), float((N @ np.array([24.0, -P.RM_H + 0.6, 10.9]) - 0.15) / np.linalg.norm(N)))
    m, _ = S.biggest(m)
    return m


PARTS = {"arka_taban": (base, "metal_dark"), "arka_kabuk": (shell, "metal"), "batarya_kapagi": (deck, "metal_dark"),
         "usb_tapa": (usb_plug, "tpu"),
         **{f"yastik_{a}_{b}": ((lambda n=f"yastik_{a}_{b}": cushion(n)), "tpu") for a in ("sol", "sag") for b in ("ust", "alt")}}

if __name__ == "__main__":
    import time
    print("modul x", round(origin_x(), 2))
    for k, (fnc, mat) in PARTS.items():
        t = time.time()
        m = fnc()
        b = [round(v, 1) for v in m.bounding_box()]
        rho = P.TPU_RHO if mat == "tpu" else P.PLA_RHO
        print(f"{k:16s} hacim {m.volume()/1000:6.2f} cm3  dolu {m.volume()*rho:5.1f} g  ucgen {m.num_tri():7d}  govde {len(m.decompose())}  gen {m.genus():3d}  {b}  {time.time()-t:.1f}s")
