"""Satin alinan parcalar ve butun baglanti elemanlari (kati). Cakisma, takma yolu ve gorsel icin.
Her kayit: (ad, Manifold, malzeme). Vidalar: Screw kaydi (bas, govde, eksen) ayrica tutulur."""
import math
import os
import numpy as np
import manifold3d as mf
import trimesh
import p41 as P
import sdfk as S
import rear as RR

HERE = os.path.dirname(os.path.abspath(__file__))
_c = {}


def memo(f):
    def g(*a):
        k = (f.__name__,) + a
        if k not in _c:
            _c[k] = f(*a)
        return _c[k]
    return g


# ------------------------------------------------------------------ vida yardimcisi
def screw(p, d, L, dia, head_d, head_h, csk=False, hexa=False, rot=0.0):
    """p: basin oturma yuzu merkezi (havsada bas ust yuzu), d: ilerleme yonu. -> (bas, govde)"""
    d = np.array(d, float) / np.linalg.norm(d)
    p = np.array(p, float)
    if csk:
        h = S.m_cyl(p, p + head_h * d, head_d / 2, dia / 2)
        s = S.m_cyl(p + head_h * 0.9 * d, p + L * d, dia / 2)
    elif hexa:
        h = S.m_cyl(p - head_h * d, p, head_d / 2 / math.cos(math.pi / 6), n=6)
        s = S.m_cyl(p, p + L * d, dia / 2)
    else:
        h = S.m_cyl(p - head_h * d, p, head_d / 2)
        s = S.m_cyl(p, p + L * d, dia / 2)
    return h, s


def ring(p, d, r0, r1, t):
    d = np.array(d, float) / np.linalg.norm(d)
    p = np.array(p, float)
    return S.m_cyl(p, p + t * d, r1) - S.m_cyl(p - d, p + (t + 1) * d, r0)


# ================================================================== TUP (yerel, sol)
def tube_parts():
    """[(ad, kati, malzeme)] tup yerelinde."""
    if "tp" in _c:
        return _c["tp"]
    o = []
    X, h = P.X_HQB, P.HQ_W / 2
    pcb = S.m_box(X, X + P.HQ_T, -h, h, -h, h)
    for sy in (1, -1):
        for sz in (1, -1):
            pcb = pcb - S.m_cyl((X - 1, sy * P.HQ_HOLE, sz * P.HQ_HOLE), (X + 3, sy * P.HQ_HOLE, sz * P.HQ_HOLE), 1.25)
    cam = pcb + S.m_cyl((X + P.HQ_T - 0.1, 0, 0), (X + P.HQ_T + P.HQ_HOUSING_L, 0, 0), P.HQ_HOUSING_D / 2)
    cam = cam + S.m_cyl((X + P.HQ_RING_X0, 0, 0), (X + P.HQ_RING_X1, 0, 0), P.HQ_RING_D / 2) + S.m_cyl((X + P.HQ_T, 0, 0), (X + P.HQ_RING_X1 - 0.5, 0, 0), 15.0)
    cam = cam + S.m_box(X + P.HQ_LOCK_X0, X + P.HQ_LOCK_X1, -P.HQ_LOCK_W / 2, P.HQ_LOCK_W / 2, -P.HQ_LOCK_Z, -12)
    cam = cam + S.m_box(X - P.HQ_FFC_H, X + 0.1, -P.HQ_FFC_W / 2, P.HQ_FFC_W / 2, h - 5.71 - 0.6, h - 0.6)      # FFC soketi (ustte)
    o.append(("kamera", cam, "pcb"))
    o.append(("lens", S.m_cyl((P.X_LENS_FL, 0, 0), (P.X_LENS_F, 0, 0), P.LENS_D / 2) - S.m_cyl((P.X_LENS_F - 1.6, 0, 0), (P.X_LENS_F + 1, 0, 0), 12.0), "lens"))
    # ekran: resmi STEP agi; modul (xm, ym, zm) -> tup (x = X_GLASS + zm + 3.15, y = ym, z = -xm)
    t = trimesh.load(os.path.join(HERE, "lcd_module_step.stl"))
    v = t.vertices
    w = np.c_[P.X_GLASS + v[:, 2] + 3.15, v[:, 1], -v[:, 0]]
    lt = trimesh.Trimesh(w, t.faces, process=False)
    _c["lcd_mesh"] = lt
    ps = [S.m_cyl((P.X_GLASS, 0, 0), (P.X_GLASS + 2.0, 0, 0), 17.75), S.m_cyl((P.X_GLASS + 2.0, 0, 0), (P.X_LCD_PCB_B, 0, 0), P.LCD_PCB_R)]
    tab = S.m_box(P.X_GLASS + 0.4, P.X_LCD_PCB_B, -P.LCD_TAB_HW, P.LCD_TAB_HW, -P.LCD_TAB, -10) ^ S.m_cyl((P.X_GLASS, 0, 0), (P.X_LCD_PCB_B, 0, 0), P.LCD_TAB_MAXR)
    ps.append(tab)
    for xm, ym in P.LCD_ST:
        ps.append(S.m_cyl((P.X_LCD_PCB_B - 0.1, ym, -xm), (P.X_CARR0, ym, -xm), 1.75) - S.m_cyl((P.X_LCD_PCB_B, ym, -xm), (P.X_CARR0 + 1, ym, -xm), 0.8))
    c = P.LCD_CONN
    ps.append(S.m_box(P.X_LCD_PCB_B - 0.1, P.X_GLASS + P.LCD_DEPTH, -c[2], c[2], -c[1], -c[0]))
    lcd = ps[0]
    for q in ps[1:]:
        lcd = lcd + q
    o.append(("ekran", lcd, "pcb"))
    # PH2.0 fisi + tel kivrimi (konnektorun ustunde, z yukari)
    o.append(("ekran_fisi", S.m_box(P.X_LCD_PCB_B + 0.6, P.X_LCD_PCB_B + 5.2, -8.6, 8.6, 11.2, P.LCD_PLUG_BACK + 0.6), "wire"))
    # goz mercegi: iki kuresel yuz
    x0 = P.X_LIP + P.EP_SPACER
    R = ((P.EP_D / 2) ** 2 + ((P.EP_CENTER_T - P.EP_EDGE_T) / 2) ** 2) / (P.EP_CENTER_T - P.EP_EDGE_T)
    xm = x0 + P.EP_EDGE_T / 2
    b = S.m_cyl((xm - 5, 0, 0), (xm + 5, 0, 0), P.EP_D / 2)
    hc = P.EP_CENTER_T / 2
    b = b ^ mf.Manifold.sphere(R, 160).translate([xm - hc + R, 0, 0]) ^ mf.Manifold.sphere(R, 160).translate([xm + hc - R, 0, 0])
    o.append(("goz_mercegi", b, "glass"))
    _c["tp"] = o
    return o


def tube_screws():
    """[(ad, (bas, govde), eksen yonu, bas konumu, surucu capi)]"""
    o = []
    for i, (sy, sz) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        p = (P.X_CARR0, sy * P.HQ_HOLE, sz * P.HQ_HOLE)
        o.append((f"M2.5x16_yigin{i}", screw(p, (1, 0, 0), P.STACK_L, 2.5, 4.7, 1.6), (1, 0, 0), p, 4.5))
    for i, (xm, ym) in enumerate(P.LCD_ST):
        p = (P.X_P1, ym, -xm)
        o.append((f"M2x4_ekran{i}", screw(p, (-1, 0, 0), 4, 2.0, *P.HEAD["M2"]), (-1, 0, 0), p, 4.0))
    import tube as T
    for i, s in enumerate((1, -1)):
        zc = -float(T._surf_z(*P.CHIN_SCREW)) + 0.2
        p = (P.CHIN_SCREW[0], s * P.CHIN_SCREW[1], zc)
        o.append((f"M3x6h_cene{i}", screw(p, (0, 0, 1), 6, 3.0, *P.HEAD["M3csk"], csk=True), (0, 0, 1), p, 5.0))
    return o


def tube_inserts():
    import tube as T
    o = []
    for i, s in enumerate((1, -1)):
        zc = -float(T._surf_z(*P.CHIN_SCREW)) + P.CHIN_T + 0.3
        o.append((f"ins_M3_cene{i}", S.m_cyl((P.CHIN_SCREW[0], s * P.CHIN_SCREW[1], zc), (P.CHIN_SCREW[0], s * P.CHIN_SCREW[1], zc + 4.0), 2.3) - S.m_cyl((P.CHIN_SCREW[0], s * P.CHIN_SCREW[1], zc - 1), (P.CHIN_SCREW[0], s * P.CHIN_SCREW[1], zc + 6), 1.5), "brass"))
    return o


# ================================================================== KOPRU + CATAL (dunya)
def bridge_parts():
    o = []
    x, z = P.CROWN_X, P.CROWN_PAN_Z - P.CROWN_PAN_T
    enc = S.m_box(x - P.ENC_L / 2, x + P.ENC_L / 2, -P.ENC_W / 2, P.ENC_W / 2, z - P.ENC_H, z)
    enc = enc + S.m_cyl((x, 0, z - 0.1), (x, 0, z + 7.0), P.ENC_BUSH_D / 2)
    sh = S.m_cyl((x, 0, z + 6.9), (x, 0, z + P.ENC_SHAFT_L), 3.0) - S.m_box(x + 1.5, x + 5, -5, 5, z + 7.5, z + 20)
    enc = enc + sh + S.m_box(x - 6.5, x + 6.5, -5, 5, z - P.ENC_H - 2.6, z - P.ENC_H + 0.1)
    o.append(("enkoder", enc, "steel"))
    o.append(("enkoder_somunu", ring((x, 0, P.CROWN_PAN_Z), (0, 0, 1), 3.55, 5.6, 2.2), "steel"))
    x1 = P.IR_X1
    o.append(("tir_lens", S.m_cyl((x1 - P.IR_OPT_H, 0, P.IR_Z), (x1, 0, P.IR_Z), 6.5, P.IR_OPT_D / 2), "glass"))
    o.append(("ir_yildiz", S.m_cyl((x1 - P.IR_OPT_H - 1.6, 0, P.IR_Z), (x1 - P.IR_OPT_H - 0.0, 0, P.IR_Z), 9.9), "steel"))
    return o


def hinge_hw(side, phase=2):
    y = side * P.HY
    c = lambda x: (x, y, P.HZ)
    ax = (-1, 0, 0)
    o = [(f"M5_puli_on_{side}", ring(c(P.KN_X1 + 0.1), (1, 0, 0), 2.65, 5.0, 1.0), "steel"),
         (f"M5_puli_arka_{side}", ring(c(P.LUG_AX1 + 0.1), (1, 0, 0), 2.65, 5.0, 1.0), "steel"),
         (f"M5_konik_{side}", ring(c(P.BOLT_SEAT), (1, 0, 0), 2.65, 5.5, 1.6), "steel")]
    nut = S.m_prism(S.hexagon(P.M5_NUT_AF - 0.05, y, P.HZ, 0), "x", P.LUG_AX0 + P.NUT_SEAT - P.M5_NUT_H, P.LUG_AX0 + P.NUT_SEAT) - S.m_cyl((40, y, P.HZ), (60, y, P.HZ), 2.5)
    o.append((f"M5_somun_{side}", nut, "steel"))
    p = c(P.BOLT_SEAT + 1.6)
    sc = [(f"M5x30_mentese_{side}", screw(p, ax, 30, 5.0, 9.4, 2.75), ax, p, 5.0)]
    return o, sc


def bridge_screws():
    o = []
    for s in (1, -1):
        p = (78.3, s * P.CAPSCREW[0], P.CAPSCREW[1])
        o.append((f"M2.5x8_kopru_{s}", screw(p, (-1, 0, 0), 8, 2.5, *P.HEAD["M2.5"]), (-1, 0, 0), p, 4.5))
    return o


def fork_hw():
    """catal mafsallari. -> (sabit parcalar, vidalar)  ust mafsalin dis pullari ve somunlari cekirdege aittir (kalkmaz)."""
    o, sc = [], []
    for s in (1, -1):
        d = (0, s, 0)
        L = lambda y: (P.PL[0], s * y, P.PL[1])
        U = lambda y: (P.PU[0], s * y, P.PU[1])
        o.append((f"M4_genis_{s}", ring(L(P.LUGP_Y[1] + 0.1), d, 2.15, 6.0, 1.0), "steel"))
        seat = P.ARM_Y[1] - P.ARM_REC_L
        o.append((f"M4_konik_{s}", ring(L(seat), d, 2.15, 4.5, 1.3), "steel"))
        y0, y1 = sorted((s * (13.4 - P.M4_NUT_H), s * 13.4))
        o.append((f"M4_somun_{s}", S.m_prism(S.hexagon(P.M4_NUT_AF - 0.05, *P.PL, 0), "y", y0, y1) - S.m_cyl(L(5), L(20), 2.0), "steel"))
        p = L(seat + 1.3)
        sc.append((f"M4x12_catal_{s}", screw(p, (0, -s, 0), 12, 4.0, P.M4_BTN_D, P.M4_BTN_H), (0, -s, 0), p, 4.0))
        o.append((f"M5_genis_ic_{s}", ring(U(P.ARM_Y[1] + 0.1), d, 2.7, 7.5, 1.2), "steel"))
        o.append((f"M5_genis_dis_{s}", ring(U(P.PYL_Y[1]), d, 2.7, 7.5, 1.2), "steel"))
        o.append((f"M5_konik_ust_{s}", ring(U(P.PYL_Y[1] + 1.2), d, 2.65, 5.5, 1.6), "steel"))
        y0, y1 = sorted((s * (P.KNOB_Y0 + 0.02), s * (P.KNOB_Y0 + (4.7 if s < 0 else 5.0))))
        o.append((f"M5_somun_ust_{s}", S.m_prism(S.hexagon(P.M5_NUT_AF - 0.05, *P.PU, 0), "y", y0, y1) - S.m_cyl(U(20), U(50), 2.5), "steel"))
        p = U(P.ARM_Y[0] + P.ARM_HEX_U)
        h = S.m_prism(S.hexagon(P.M5_NUT_AF - 0.05, *P.PU, 90), "y", *sorted((s * (P.ARM_Y[0] + P.ARM_HEX_U - 3.5), s * (P.ARM_Y[0] + P.ARM_HEX_U))))
        sc.append((f"M5x20_catal_{s}", (h, S.m_cyl(p, U(P.ARM_Y[0] + P.ARM_HEX_U + 20), 2.5)), d, p, 0.0))
    # dayama setskurlari M3x12: ucu cekirdegin rafina dayanir
    for s in (1, -1):
        y = s * (P.ARM_Y[0] + P.ARM_Y[1]) / 2
        c = lambda k: (P.PU[0] + P.STOP_Q[0] + k * P.STOP_U[0], y, P.PU[1] + P.STOP_Q[1] + k * P.STOP_U[1])
        o.append((f"M3x12_dayama_{s}", S.m_cyl(c(-12.05), c(-0.05), 1.5), "steel"))
    return o, sc


# ================================================================== ARKA MODUL (yerel)
def rear_parts():
    o = []
    so = P.PI_SO
    U = lambda by: P.PI_U0 + 56 - by
    V = lambda bx: P.PI_VT - bx

    def b(bx0, bx1, by0, by1, w0, w1):
        return RR.bay(S.m_box(*sorted((U(by0), U(by1))), *sorted((V(bx0), V(bx1))), w0, w1), -1)
    t = so + 1.6
    pcb = b(0, 85, 0, 56, so, t)
    for bx, by in RR.PI_HOLES:
        pcb = pcb - RR.bay(S.m_cyl((U(by), V(bx), 0), (U(by), V(bx), 9), 1.35), -1)
    pi = pcb + b(8.0, 15.5, -1.2, 6.2, t - 0.1, t + 3.2)                                   # USB-C
    pi = pi + b(22.5, 29.2, -1.2, 6.4, t - 0.1, t + 3.4) + b(35.9, 42.6, -1.2, 6.4, t - 0.1, t + 3.4)     # HDMI
    pi = pi + b(47.3, 50.3, 0.7, 16.3, t - 0.1, t + 5.5) + b(53.5, 56.5, 0.7, 16.3, t - 0.1, t + 5.5)     # MIPI (dik tip varsayildi)
    pi = pi + b(65.0, 87.5, 2.2, 18.2, t - 0.1, t + 13.8)                                 # Ethernet
    pi = pi + b(69.5, 88.0, 22.4, 35.8, t - 0.1, t + 16.0) + b(69.5, 88.0, 40.3, 53.7, t - 0.1, t + 16.0)   # USB
    pi = pi + b(-2.6, 13.0, 22.0, 34.0, so - 1.5, so + 0.1)                               # microSD (altta, 2.6 tasar)
    pi = pi + b(0.6, 4.4, 38.5, 49.0, t - 0.1, t + 5.0)                                   # PCIe FPC
    o.append(("pi5", pi, "pcb"))
    o.append(("sogutucu", b(6.5, 59.5, 17.2, 48.6, t + 0.6, t + P_COOL), "steel"))
    hd = b(7.1, 57.9, 49.9, 55.0, t - 0.1, t + 2.6) + b(6.6, 58.4, 49.9, 55.0, t + 2.6, t + 11.2)
    o.append(("gpio_yuva", hd, "black"))
    o.append(("gpio_teller", b(7.0, 58.0, 49.2, 56.6, t + 11.2, t + 13.6), "wire"))
    # hucre + sunger payi
    u0, u1 = P.CELL_U
    o.append(("hucre", RR.bay(S.m_box(u0 + 1.0, u0 + 61.0, -50.0, 50.0, 0.6, 12.1), 1), "batt"))
    # kartlar (batarya kapaginin ustunde). yuk_anahtari: Pololu 2810, 15.2 x 15.2 mm (pololu.com)
    w = P.CELL_W + P.DECK_T + 0.5
    for nm, uu0, uu1, v0, v1, hh, mat in BOARDS:
        m = S.m_box(uu0, uu1, v0, v1, w, w + 1.6) + S.m_box(uu0 + 1.5, uu1 - 1.5, v0 + 1.5, v1 - 1.5, w + 1.5, w + hh)
        o.append((nm, RR.bay(m, 1), mat))
    ux, uw_ = RR.USB_U, RR.USB_W
    yb = -P.RM_H + RR.USB_DEEP + P.RM_WALL + 0.35
    m = S.m_box(ux - 8.8, ux + 8.8, yb + 0.6, yb + 24.0, uw_ - 3.2, uw_ - 1.6) + S.m_box(ux - 4.5, ux + 4.5, yb, yb + 7.4, uw_ - 1.65, uw_ + 1.6) + S.m_box(ux - 6.5, ux + 6.5, yb + 9, yb + 22, uw_ - 1.65, uw_ + 2.6)
    o.append(("sarj_karti", RR.bay(m, 1), "board"))
    # surgulu anahtar (alt duvar)
    y0 = -P.RM_H + P.RM_WALL
    m = S.m_box(RR.SW_X - 9.2, RR.SW_X + 9.2, y0 + 0.05, y0 + 0.6, RR.SW_Z - 2.75, RR.SW_Z + 2.75) + S.m_box(RR.SW_X - 4.4, RR.SW_X + 4.4, y0 + 0.5, y0 + 5.5, RR.SW_Z - 2.7, RR.SW_Z + 2.7) + S.m_box(RR.SW_X - 3.6, RR.SW_X - 0.2, y0 - 2.4, y0 + 0.5, RR.SW_Z - 1.7, RR.SW_Z + 1.7)
    o.append(("anahtar", m, "steel"))
    return o


P_COOL = 13.5
BOARDS = [("boost", 6.0, 28.0, -14.0, 32.0, 8.0, "board"), ("bms", 32.0, 44.0, -2.0, 42.0, 4.0, "board"),
          ("yuk_anahtari", 41.0, 56.3, -24.0, -8.7, 3.6, "board"), ("ir_surucu", 46.0, 57.0, -2.0, 13.0, 3.4, "board")]


def rear_screws():
    """-> yerel cercevede vidalar"""
    o = []
    for i, (x, y) in enumerate(RR.BOSS):
        z = float(RR.base_z(x, top=False)) + 0.40
        p = (x, y, z)
        o.append((f"M3x8h_kabuk{i}", screw(p, (0, 0, 1), 8, 3.0, *P.HEAD["M3csk"], csk=True), (0, 0, 1), p, 5.0))
    M = lambda m, s: RR.bay(m, s)
    nrm = {1: np.array([P.RM_S, 0, P.RM_C]), -1: np.array([-P.RM_S, 0, P.RM_C])}

    def bp(u, v, w, s):
        return np.array([s * (u * P.RM_C + w * P.RM_S), v, -u * P.RM_S + w * P.RM_C])
    for i, (bx, by) in enumerate(RR.PI_HOLES):
        u, v = RR.pi_uv(bx, by)
        p = bp(u, v, P.PI_SO + 1.6, -1)
        o.append((f"M2.5x5_pi{i}", screw(p, -nrm[-1], 5, 2.5, *P.HEAD["M2.5"]), tuple(-nrm[-1]), tuple(p), 4.5))
    for i, (u, v) in enumerate(RR.DECK_SCREW):
        p = bp(u, v, P.CELL_W + P.DECK_T, 1)
        o.append((f"M2.5x6_kapak{i}", screw(p, -nrm[1], 6, 2.5, *P.HEAD["M2.5"]), tuple(-nrm[1]), tuple(p), 4.5))
    for i, s in enumerate((1, -1)):
        p = (RR.SW_X + s * 7.0, -P.RM_H + 0.95, RR.SW_Z)
        o.append((f"M2x5h_anahtar{i}", screw((p[0], -P.RM_H + 0.02, p[2]), (0, 1, 0), 5, 2.0, 3.8, 1.2, csk=True), (0, 1, 0), (p[0], -P.RM_H + 0.02, p[2]), 3.5))
    return o


def rear_inserts():
    o = []
    for i, (x, y) in enumerate(RR.BOSS):
        z = float(RR.base_z(x)) + P.RM_PAD + 0.1
        o.append((f"ins_M3_kabuk{i}", ring((x, y, z), (0, 0, 1), 1.5, 2.3, 4.0), "brass"))
    for i, (bx, by) in enumerate(RR.PI_HOLES):
        u, v = RR.pi_uv(bx, by)
        o.append((f"ins_M25_pi{i}", RR.bay(ring((u, v, P.PI_SO), (0, 0, -1), 1.25, 1.75, 4.0), -1), "brass"))
    for i, (u, v) in enumerate(RR.DECK_SCREW):
        o.append((f"ins_M25_kapak{i}", RR.bay(ring((u, v, P.CELL_W), (0, 0, -1), 1.25, 1.75, 4.0), 1), "brass"))
    return o
