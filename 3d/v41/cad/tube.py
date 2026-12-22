"""Optik tup: kovan (goz tarafi) + orta govde (kamera + mentese gobegi) + siperlik + ekran tasiyici +
mercek halkasi + ara halkalar + TPU parcalar. Sol tup, yerel cerceve (ic yan = -y)."""
import math
import numpy as np
import manifold3d as mf
import p41 as P
import sdfk as S
import tirtik as TR

fa, fn = S.pch(P.FORM_X, P.FORM_A), S.pch(P.FORM_X, P.FORM_N)
H = 0.35                                   # izgara (cizim); disa aktarimda 0.28


def _area(p):
    p = np.array(p)
    return 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])


def outer(X, Y, Z, da=0.0):
    a = fa(X) + np.float32(da)
    return S.sd_superell(Y, Z, a, a, fn(X))


def xp_chin(Z):
    """kovan / orta govde birlesim egrisi: ustte dik cizgi, altta one uzanan cene."""
    t = np.clip((3.5 - Z) / 27.0, 0, 1)
    return P.X_P1 + (P.X_CHIN - P.X_P1) * (t * t * t * (t * (6 * t - 15) + 10)) ** 0.92


def _tray_solid(X, Y, Z):
    """kablo tepsisinin tasiyici eti: ust duvar ile z=TRAY_Z-1.3 arasi; arkada 45 derece rampa."""
    zb = P.TRAY_Z - 1.4 + np.maximum(0, P.TRAY_X0 - 2.6 - X) + 2.4 * S.sstep(X, 37.2, 38.6)      # ekranin ustunde yukari cekik (kovan takilirken inip kalkar)
    return S.hmax(zb - Z, np.abs(Y) - (P.TRAY_HW + 4.4))


# ------------------------------------------------------------------ KOVAN
def barrel(h=H):
    g = S.Grid((P.X_B0 - 1, -26, -26), (P.X_CHIN + 1, 26, 26), h)

    def f(X, Y, Z):
        fo = outer(X, Y, Z)
        # ic bosluk: x>9'da dis yuzeyi takip eder, isik tuneli her yerde acik
        cav = S.hmax(fo + P.WALL, 9.0 - X, S.neg(_tray_solid(X, Y, Z)))
        # arka ve on (cene) sinirlari, kenarlar yuvarlak
        b = S.smax(fo, P.X_B0 - X, 1.6)
        b = S.smax(b, X - (xp_chin(Z) - P.GAP / 2), 2 * P.EDGE)
        # x > X_P1'de yalniz cene kabugu kalir (tepsi eti ileri tasmaz)
        return S.hmax(b, S.neg(cav))
    m = g.mesh(f)
    # isik tuneli + mercek yuvasi + dudak
    m = m - S.m_cyl((P.X_LIP, 0, 0), (P.X_P1 + 1, 0, 0), P.R_TUN)
    m = m - S.m_cyl((P.X_B0 - 1, 0, 0), (P.X_LIP + 0.1, 0, 0), 15.8)
    m = m - S.m_cyl((P.X_LIP - 1.0, 0, 0), (P.X_LIP + 0.01, 0, 0), 14.8, 15.8)
    # goz lastigi olugu
    ring = S.m_cyl((-2.2, 0, 0), (0.9, 0, 0), 24) - S.m_cyl((-3, 0, 0), (2, 0, 0), 18.95)
    m = m - ring
    # birlesim yuzunun ic tarafi orta govdeye degsin: ust yarida duz yuz (golge boslugu yalniz disarida)
    # ust kablo tepsisi: taban TRAY_Z; on ucta ekranin ustunden acik
    t = S.m_box(P.TRAY_X0, P.X_P1 + 1, -P.TRAY_HW, P.TRAY_HW, P.TRAY_Z, 30)
    t = t + S.m_box(38.4, P.X_P1 + 1, -8.6, 8.6, 10, 30)
    m = m - t
    # serit cikisi: ic kenarda 60 derece yatik yuzey (serit buradan koprunun yan esigine cikar)
    ex = S.m_prism([(-P.TRAY_HW + 0.5, P.TRAY_Z), (-P.TRAY_HW + 0.5, 30), (-16.0, 30), (-P.TRAY_HW - 1.2, P.TRAY_Z + 1.2)], "x",
                   P.FOLD_X0 - 0.8, P.FOLD_X1 + 0.8)
    m = m - ex
    m = m - lid_recess() + lid_bead()
    # burun tarafi perdesi: arka ucu 45 derece (goz ucu tablada: desteksiz), dibi tupe yumusak iner
    def fin(X, Y, Z):
        fo = outer(X, Y, Z)
        x0 = P.FIN_X[0]
        top = np.minimum(27.3 - 0.125 * np.maximum(X - 28.0, 0), 17.3 + (X - 15.0))
        fn_ = S.smax(S.shell_max(P.FIN_Y1 - Y, Y - P.FIN_Y0 - 3.0, x0 - X, X - P.FIN_X[1]), (Z - top) * 0.72, 0.8)
        return S.hmax(S.smin(fo, fn_, 2.2), Y - P.FIN_Y0, -17.5 - Y, x0 - X, X - P.FIN_X[1], -fo - 1.0, 10.0 - Z)
    m = m + S.Grid((P.FIN_X[0] - 1, -18.5, 10.0), (P.FIN_X[1] + 1, -11.5, 30.0), 0.25).mesh(fin)
    # ust kancalar (orta govdenin ic cikintisinin altina girer)
    for s in (1, -1):
        y0, y1 = sorted((s * 11.6, s * 16.4))
        # arka yuzu 45 derece (goz ucu tablada basilirken desteksiz)
        arm = S.m_prism([(45.4, 18.75), (51.2, 18.75), (51.2, 22.0), (50.6, 22.0), (49.6, 20.6), (47.4, 20.6), (44.0, 23.4), (40.75, 23.4)], "y", y0, y1)
        m = m + (arm ^ _inner_env(h, 0.25, 40.0, 52.0))
    # cene vidalari
    for s in (1, -1):
        zc = -float(_surf_z(P.CHIN_SCREW[0], P.CHIN_SCREW[1]))
        m = m - S.m_csk((P.CHIN_SCREW[0], s * P.CHIN_SCREW[1], zc + 0.05), (0, 0, 1), P.M3_CLR / 2, 3.4, 8)
    m, cut = S.biggest(m)
    return m


def _surf_z(x, y):
    a, n = float(fa(np.array([x]))[0]), float(fn(np.array([x]))[0])
    return a * (1 - (abs(y) / a) ** n) ** (1 / n)


_env = {}


def _inner_env(h, d, x0, x1):
    """dis kabugun d kadar icine cekilmis zarfi (parca kirpmak icin)."""
    k = (h, d, x0, x1)
    if k not in _env:
        g = S.Grid((x0 - 1, -26, -26), (x1 + 1, 26, 26), 0.4)
        _env[k] = g.mesh(lambda X, Y, Z: S.hmax(outer(X, Y, Z) + P.WALL + d, x0 - X, X - x1))
    return _env[k]


# ------------------------------------------------------------------ KABLO KAPAGI (boyunlu, govdeyle ayni malzeme)
def _outline_sdf(X, Y):
    return S.sd_rrect(X - (P.LID_X0 + P.LID_X1) / 2, Y, (P.LID_X1 - P.LID_X0) / 2, P.LID_HW, 5.0)


LID_T = 1.6
LID_TNG = (1.2, 1.15, 2.1, 6.5)                        # on dil: uzunluk, yuzeyden derinlik (ust, alt), yari genislik
BEAD_D, BEAD_R = 0.95, 0.35                            # tik boncugu (kovanda), olugu kapagin arka kenarinda


def lid_recess():
    """kapagin oturdugu cep: dis yuzeyden 1.7 mm derin + onde dil yarigi."""
    pts = S.rrect_poly((P.LID_X1 - P.LID_X0) / 2 + 0.15, P.LID_HW + 0.15, 5.0, (P.LID_X0 + P.LID_X1) / 2, 0.0, 12)
    prism = mf.Manifold.extrude(mf.CrossSection([pts]), 14).translate([0, 0, 14])
    g = S.Grid((P.LID_X0 - 2, -13, 12), (P.LID_X1 + 3, 13, 27), 0.25)
    band = g.mesh(lambda X, Y, Z: -(outer(X, Y, Z) + LID_T + 0.1))
    L, d0, d1, w = LID_TNG
    slot = g.mesh(lambda X, Y, Z: S.hmax(X - (P.LID_X1 + L + 0.25), (P.LID_X1 - 2.0) - X, np.abs(Y) - w - 0.3, outer(X, Y, Z) + d0 - 0.15, -(outer(X, Y, Z) + d1 + 0.15)))
    return (prism ^ band) + slot


def lid_bead(grow=0.0, w=5.0):
    """cebin arka duvarindaki tik boncugu; grow > 0: kapaktaki olugu."""
    g = S.Grid((P.LID_X0 - 1.5, -8, 16), (P.LID_X0 + 1.5, 8, 26), 0.2)
    return g.mesh(lambda X, Y, Z: S.hmax(np.sqrt((X - P.LID_X0 + 0.08) ** 2 + (outer(X, Y, Z) + BEAD_D) ** 2) - (BEAD_R + grow), np.abs(Y) - w))


def lid(h=0.25):
    """tepsi kapagi + boyun: tupun ustuyle bir yuzey; ic kenari koprunun icine yukselir, seridi ve telleri tamamen saklar.
    On dili orta govdeye sokulur, arkasi asagi bastirilinca tik diye oturur. Arka kenari ustunde dik basilir: katmanlari tupunkiyle ayni yonde."""
    g = S.Grid((P.LID_X0 - 1.5, -14, 14), (P.LID_X1 + 2.5, 13, P.NK_Z + 1.5), h)

    def f(X, Y, Z):
        fo = outer(X, Y, Z)
        o = _outline_sdf(X, Y)
        # boyun duvari ve uc bloklari: duvar kopru eteginin icine girer; arkada kopru govdesinin altinda duz bir pahla alcalir
        x0, x1, x2, x3 = P.NK_X
        zr = P.NK_ZE + (P.NK_ZM - P.NK_ZE) * np.clip((X - x0 - 0.6) / (x1 + 0.4 - x0 - 0.6), 0, 1)
        wall = S.smax(S.shell_max(x0 - X, X - x3, P.NK_YE - Y, Y - P.NK_Y0), Z - zr, 0.9)                     # alcak kisim (butun boy)
        blade = S.smax(S.smax(S.smax(29.7 - X, X - 44.35, 0.5), S.smax(P.NK_Y1 - Y, Y - P.NK_Y0, 0.01), 0.4), Z - P.NK_Z, 0.9)      # etegin icine giren dil
        b = S.smin(fo, S.arr(S.hmin(wall, blade)), 4.5)                      # tupten kopruye akan ic bukey gecis
        plan = S.hmin(o, S.hmax(x0 - X, X - x3, P.NK_YE - Y, Y - P.NK_Y0))   # ustten gorunus: kapak konturu + boyun
        low = S.hmin(fo + LID_T, S.hmax(fo - 0.15, S.neg(o)))                # alt yuz: cepte tup etinin yerini alir, disarida tupun 0.15 ustunde kalir
        gate = S.hmax(x1 - X, X - x2, Y - P.NK_Y1)                           # serit gecidi
        ye = np.where(X > 36.0, np.float32(-10.5), np.float32(P.NK_YE))        # on uc bloku kisa: dik baskida 1.6 mm'den uzun cikinti kalmasin
        inner = S.hmax(P.NK_YE + 1.6 * (1 - S.sstep(Z, 23.0, 31.0)) - Y, ye - Y)              # uc bloklarin govdeye bakan yuzu: altta 1.6 mm geri (IPD donusune pay)
        ends = S.hmin(P.NK_Y1 - 0.05 - Y, Z - P.NK_ZE)                       # uc bloklar (duvarin arkasi) kopru yataginin altinda biter
        return S.hmax(b, plan, x0 - X, inner, ends, S.neg(low), S.neg(gate))
    m = g.mesh(f)
    L, d0, d1, w = LID_TNG
    tng = g.mesh(lambda X, Y, Z: S.hmax(X - (P.LID_X1 + L), (P.LID_X1 - 1.7) - X, np.abs(Y) - w, outer(X, Y, Z) + d0, -(outer(X, Y, Z) + d1)))
    m = m + tng - lid_bead(0.1, 5.5)
    # tirnak cukuru yok: kopru sokulunce boyundan tutup arkasi yukari cekilir
    m, _ = S.biggest(m)
    return m


# ------------------------------------------------------------------ ORTA GOVDE
def _knuckle(X, Y, Z):
    """mentese gobegi + tup omzuna yumusak inen boyun."""
    hy = -(P.IPD_NOM / 2 - P.HY)
    r = np.sqrt((Y - hy) ** 2 + (Z - P.HZ) ** 2) - P.KN_R
    d, t = S.sd_seg2(Y, Z, (hy, P.HZ), (-9.5, 17.0))
    web = d - (5.6 + 2.2 * t)
    return S.smin(r, web, 5.0)


def ring_x(Y, Z):
    """on halkanin arka yuzu: mentese boynunun altinda geride (58), baska yerde 60.4."""
    k = S.sstep(-Y, 1.0, 5.0) * S.sstep(Z, 4.0, 8.0)
    return P.X_RING1 - (P.X_RING1 - P.X_RING0) * k


def mid(h=H):
    g = S.Grid((P.X_P1 - 1, -27, -26), (P.X_P2 + 1, 26, 42), h)

    def f(X, Y, Z):
        fo = outer(X, Y, Z)
        b = S.smin(fo, _knuckle(X, Y, Z), 7.0)
        # gobek ve boyun yalniz x >= KN_X0; arka yuzu duz (surtunme yuzu), dipte tupe yumusak iner
        bk = S.smax(b, P.KN_X0 - X, 1.2)
        b = np.minimum(fo, bk)
        # on yuz (tabla), arka yuz + cene egrisi
        b = S.smax(b, X - P.X_P2, 1.0)
        b = S.smax(b, (xp_chin(Z) + P.GAP / 2) - X, 2 * P.EDGE)
        # ic bosluk: X_RING0'a kadar kabuk
        return S.hmax(b, S.neg(S.hmax(fo + P.WALL, X - ring_x(Y, Z))))
    skin = g.mesh(f)

    # halkanin ceneden iceride kalan kismi (cene altindaki basamak)
    def core(X, Y, Z):
        fo = outer(X, Y, Z)
        return S.hmax(fo + P.CHIN_T + 0.3, ring_x(Y, Z) - X, X - P.X_P2)

    def boss(X, Y, Z):                                                  # cene insertlerinin cevresi
        fo = outer(X, Y, Z)
        r = np.sqrt((X - P.CHIN_SCREW[0]) ** 2 + (np.abs(Y) - P.CHIN_SCREW[1]) ** 2) - 3.6
        return S.hmax(fo + P.CHIN_T + 0.3, r, Z + 15.6, X - P.X_P2)
    m = skin + g.mesh(core) + g.mesh(boss)
    # kamera halkasi gecisi, odak kilit centigi
    m = m - S.m_cyl((P.X_RING0 - 1, 0, 0), (P.X_P2 + 1, 0, 0), P.HQ_RING_D / 2 + 0.4)
    m = m - S.m_box(P.X_RING0 - 1, P.X_HQB + P.HQ_LOCK_X1 + 1.0, -P.HQ_LOCK_W / 2 - 0.5, P.HQ_LOCK_W / 2 + 0.5, -P.HQ_LOCK_Z - 0.4, -10)
    # siperlik yuvasi: soket + 45 derece tavan + suengue (bayonet) kanallari
    m = m - S.m_cyl((P.SOCK_X0, 0, 0), (P.X_P2 + 1, 0, 0), P.SOCK_R)
    rg = P.SOCK_R + P.BAYO_H + 0.25
    m = m - S.m_cyl((P.SOCK_X0 - (P.SOCK_R - 18.4), 0, 0), (P.SOCK_X0 + 0.01, 0, 0), 18.4, P.SOCK_R)
    for k in range(4):
        a0 = 45 + 90 * k
        ent = _sector(rg, P.SOCK_X0, P.X_P2 + 1, a0 - P.BAYO_TW - P.BAYO_W / 2 - 1.5, a0 - P.BAYO_TW + P.BAYO_W / 2 + 1.5)
        # kilit kanali: serbest yol -> 0.2 mm tumsek (tik) -> bosluksuz yuva
        e = P.BAYO_W / 2
        lock = _sector(rg, P.SOCK_X0, P.SOCK_X0 + 2.5, a0 - P.BAYO_TW - e - 1.5, a0 - e - 2.8)
        lock = lock + _sector(rg, P.SOCK_X0, P.SOCK_X0 + 1.86, a0 - e - 3.0, a0 - e - 1.0, k=6) + _sector(rg, P.SOCK_X0, P.SOCK_X0 + 2.12, a0 - e - 1.2, a0 + e + 1.0)
        m = m - ent - lock
    # kamera ayaklari (x: PCB on yuzu -> halka), M2.5 kendinden kilavuz
    for sy in (1, -1):
        for sz in (1, -1):
            c = (sy * P.HQ_HOLE, sz * P.HQ_HOLE)
            leg = S.m_cyl((P.X_HQF, *c), (P.X_RING1 + 0.5, *c), 3.3) + S.m_cyl((P.X_RING1 - 2.5, *c), (P.X_RING1 + 0.2, *c), 3.3, 5.0)
            m = m + (leg - S.m_cyl((P.X_HQB, 0, 0), (P.X_P2, 0, 0), P.HQ_RING_D / 2 + 0.4))
            m = m - S.m_cyl((P.X_HQF - 0.1, *c), (P.X_CARR0 + P.STACK_L + 0.8, *c), P.M25_PIL / 2)
    # kapagin kenarina ic destek (45 derece rampali)
    sup = S.m_prism([(P.X_P1 + 0.3, 20.9), (P.LID_X1 + 1.9, 20.9), (P.LID_X1 + 4.9, 23.9), (P.X_P1 + 0.3, 23.9)], "y", -11.4, 11.4)
    m = m + (sup ^ _inner_env(h, -0.6, P.X_P1, P.X_RING0))
    # ust kablo centigi (arkaya acik) + kapak cebi
    m = m - S.m_box(P.X_P1 - 1, P.NOTCH_X1, -P.TRAY_HW, P.TRAY_HW, 16, 23.2)
    m = m - lid_recess()
    # kanca dayamasi (ic cikinti), 45 derece alt pah
    for s in (1, -1):
        y0, y1 = sorted((s * 11.2, s * 16.8))
        led = S.m_prism([(P.X_P1 + 0.3, 21.1), (P.X_P1 + 1.9, 21.1), (P.X_P1 + 4.1, 23.5), (P.X_P1 + 0.3, 23.5)], "y", y0, y1)
        m = m + (led ^ _inner_env(h, -0.6, P.X_P1, P.X_RING0))
    # cene vidalari: M3 insert (alttan)
    for s in (1, -1):
        zc = -float(_surf_z(*P.CHIN_SCREW)) + P.CHIN_T + 0.2
        m = m - S.m_cyl((P.CHIN_SCREW[0], s * P.CHIN_SCREW[1], zc - 0.5), (P.CHIN_SCREW[0], s * P.CHIN_SCREW[1], zc + P.INS_M3_L + 1.2), P.INS_M3_D / 2)      # +1.2: vida ucu dibe dayanmasin, tasan plastige yer
    # M5 deligi
    hy = -(P.IPD_NOM / 2 - P.HY)
    m = m - S.m_cyl((P.KN_X0 - 1, hy, P.HZ), (P.KN_X1 + 1, hy, P.HZ), P.M5_CLR / 2)
    m, _ = S.biggest(m)
    return m


def _sector(r, x0, x1, a0, a1, r0=17.0, k=14):
    """x ekseni etrafinda halka dilimi (derece; aci y ekseninden z'ye)."""
    t = np.radians(np.linspace(a0, a1, k))
    pts = [(r * math.cos(u), r * math.sin(u)) for u in t] + [(r0 * math.cos(u), r0 * math.sin(u)) for u in t[::-1]]
    return S.m_prism(pts, "x", x0, x1)


# ------------------------------------------------------------------ SIPERLIK
def hood(h=H):
    g = S.Grid((P.X_P2 - 1, -26, -26), (P.X_HOOD1 + 1, 26, 26), h)

    def f(X, Y, Z):
        fo = outer(X, Y, Z)
        b = S.smax(fo, (P.X_P2 + P.GAP) - X, 2 * P.EDGE)
        b = S.smax(b, X - P.X_HOOD1, 1.0)
        # ic bosluk: arkada boyuna 45 derece konik gecis, onde duz taban
        rr = np.sqrt(Y ** 2 + Z ** 2)
        cone = rr - (P.NECK_RI + 0.0 + np.maximum(X - (P.X_P2 + 2.2), 0))
        return S.hmax(b, S.neg(S.hmax(fo + P.WALL - 0.2, cone, X - (P.X_HOOD1 - 1.8))))
    m = g.mesh(f)
    # on bilezik (lastik buna gecer)
    m = m + S.m_cyl((P.X_HOOD1 - 1.8, 0, 0), (P.X_SLV1, 0, 0), 19.1) + S.m_cyl((P.X_HOOD1 - 0.05, 0, 0), (P.X_HOOD1 + 1.3, 0, 0), 20.3, 19.0)
    m = m - S.m_cyl((P.X_HOOD1 - 2.0, 0, 0), (P.X_SLV1 + 1, 0, 0), P.LENS_D_MAX / 2 + 0.6)
    # lastik kilit olugu
    m = m - (S.m_cyl((101.2, 0, 0), (102.6, 0, 0), 24) - S.m_cyl((101, 0, 0), (103, 0, 0), 18.5))
    # boyun + 4 tirnak
    m = m + (S.m_cyl((P.SOCK_X0 + 0.5, 0, 0), (P.X_P2 + 3.0, 0, 0), P.NECK_RO) - S.m_cyl((P.SOCK_X0, 0, 0), (P.X_P2 + 4, 0, 0), P.NECK_RI))
    m = m - S.m_cyl((P.SOCK_X0, 0, 0), (P.X_P2 + 3.2, 0, 0), P.NECK_RI)
    for k in range(4):
        a0 = 45 + 90 * k
        lug = _sector(P.NECK_RO + P.BAYO_H, P.SOCK_X0 + 0.5, P.SOCK_X0 + 2.05, a0 - P.BAYO_W / 2, a0 + P.BAYO_W / 2, r0=P.NECK_RI + 0.4)
        # alt yuzune 45 derece destek pahi
        ch = S.m_cyl((P.SOCK_X0 + 2.0, 0, 0), (P.SOCK_X0 + 2.0 + 0.0 + P.BAYO_H, 0, 0), P.NECK_RO + P.BAYO_H, P.NECK_RO)
        m = m + lug
    m, _ = S.biggest(m)
    return m


# ------------------------------------------------------------------ KUCUK PARCALAR
def carrier():
    """ekran tasiyici: 4x M2x4 ekrana. Dort kosedeki ara borular kamera kartina dayanir; ayni M2.5x16 vidalar
    tasiyiciyi, karti ve orta govdeyi birlikte sikar (kamera arkadan engelsiz girer)."""
    m = _inner_env(H, 0.35, P.X_CARR0, P.X_P1)
    m = m ^ S.m_box(P.X_CARR0, P.X_P1, -30, 30, -30, 30) ^ m.translate([0, 0, -1.45])      # ust kenar 1.45 asagida: kovan asagidan gelip kalkar
    for sy in (1, -1):
        for sz in (1, -1):
            c = (sy * P.HQ_HOLE, sz * P.HQ_HOLE)
            m = m + S.m_cyl((P.X_CARR0, *c), (P.X_HQB, *c), 2.8)
    # orta pencere yukari acik: konnektor, fis, teller ve FFC ustten girer
    m = m - S.m_box(44, 53, -10.6, 10.6, -7.0, 30)
    for xm, ym in P.LCD_ST:
        c = (ym, -xm)
        m = m - S.m_cyl((44, *c), (49, *c), P.M2_CLR / 2)
        m = m - S.m_cyl((P.X_P1, *c), (49.4, *c), 2.2)                       # M2 basina yer (ara boruya degmesin)
    for sy in (1, -1):
        for sz in (1, -1):
            c = (sy * P.HQ_HOLE, sz * P.HQ_HOLE)
            m = m - S.m_cyl((44, *c), (53, *c), P.M25_CLR / 2)
    # kovanin tepsisine ve kanca kollarina yer
    for s in (1, -1):
        m = m - S.m_box(44, 53, s * 8.9, s * 12.6, 16.8, 30) - S.m_box(44, 53, s * 12.5, s * 17.4, 17.3, 30)
    m, _ = S.biggest(m)
    return m


def lens_ring():
    """mercegi onden dudaga bastiran halka (6 ezilme kaburgasi)."""
    x0 = P.X_LIP + P.EP_SPACER + P.EP_EDGE_T
    m = S.m_cyl((x0, 0, 0), (x0 + 6.0, 0, 0), P.R_TUN - 0.2) - S.m_cyl((x0 - 1, 0, 0), (x0 + 7, 0, 0), 16.05)
    for k in range(6):
        a = math.radians(60 * k + 30)
        c, s = math.cos(a), math.sin(a)
        r = P.R_TUN - 0.55
        m = m + (S.m_cyl((x0 + 0.8, r * c, r * s), (x0 + 6.0, r * c, r * s), 0.7) - S.m_cyl((x0 - 1, 0, 0), (x0 + 7, 0, 0), 16.05))
    return m


def spacer(t):
    return S.m_cyl((P.X_LIP, 0, 0), (P.X_LIP + t, 0, 0), P.R_TUN - 0.2) - S.m_cyl((P.X_LIP - 1, 0, 0), (P.X_LIP + t + 1, 0, 0), 16.05)


def eyecup():
    """TPU goz lastigi: kovan olugunu kavrar, yuze dogru yumusak acilir (dis cap 45 - burna yer)."""
    pr = [(0.7, 19.05), (0.7, 21.0), (-1.5, 21.25), (-6.0, 21.35), (-11.0, 21.9), (-14.6, 22.6), (P.X_CUP + 0.5, 22.4), (P.X_CUP, 21.7),
          (P.X_CUP + 0.1, 20.9), (-14.4, 20.3), (-10.5, 19.5), (-7.4, 18.95), (-6.4, 18.6), (-5.8, 18.1), (P.X_B0 - 0.15, 18.1),
          (P.X_B0 - 0.15, 19.35), (P.X_B0 + 0.95, 20.45), (-2.25, 20.45), (-2.05, 19.05)]          # 45 derece pah: tablaya bakan duz cikinti kisalsin
    c = mf.CrossSection([[(r, x) for x, r in pr] if _area([(r, x) for x, r in pr]) > 0 else [(r, x) for x, r in pr][::-1]])
    m = mf.Manifold.revolve(c, 160).rotate([0, 90, 0])      # z ekseni -> x
    # goz tarafindaki son halka: kare tirtik (3 sira), yuze degen dudak duz kalir
    m = m + TR.pads(21.3, 0.95, (-0.95, -4.25, -7.55), 40, 2.0, 2.0, 0.35, R_row=(21.05, 21.25, 21.42))
    return m


def front_ring():
    """TPU on halka (tupun en ucu): siperlik bilezigine gecer, lensi darbeden korur; disi 4 sira kare tirtik."""
    h = P.X_HOOD1
    pr = [(h + 0.3, 20.85), (h + 0.3, 20.45), (h + 1.4, 19.2), (101.3, 19.2), (101.5, 18.6), (102.3, 18.6),
          (102.5, 19.2), (P.X_SLV1 + 0.15, 19.2), (P.X_SLV1 + 0.15, 16.3), (P.X_FRONT - 0.9, 16.8), (P.X_FRONT, 17.7), (P.X_FRONT, 19.6),
          (P.X_FRONT - 1.4, 21.0), (h + 0.6, 21.1)]
    q = [(r, x) for x, r in pr]
    c = mf.CrossSection([q if _area(q) > 0 else q[::-1]])
    m = mf.Manifold.revolve(c, 160).rotate([0, 90, 0])
    return m + TR.pads(21.05, 0.95, (h + 2.2, h + 5.5, h + 8.8, h + 12.1), 40, 2.0, 2.0, 0.35)


PARTS = {"kovan": (barrel, "metal"), "orta": (mid, "metal"), "siperlik": (hood, "metal"), "tasiyici": (carrier, "metal_dark"),
         "mercek_halka": (lens_ring, "metal_dark"), "ara_halka": (lambda: spacer(P.EP_SPACER), "metal_dark"),
         "goz_lastigi": (eyecup, "tpu"), "on_lastik": (front_ring, "tpu"), "tup_kapak": (lid, "metal")}

if __name__ == "__main__":
    import time
    for k, (fnc, mat) in PARTS.items():
        t = time.time()
        m = fnc()
        b = [round(v, 1) for v in m.bounding_box()]
        rho = P.TPU_RHO if mat == "tpu" else P.PLA_RHO
        print(f"{k:14s} hacim {m.volume()/1000:6.2f} cm3  dolu {m.volume()*rho:5.1f} g  ucgen {m.num_tri():7d}  govde {len(m.decompose())}  gen {m.genus():3d}  {b}  {time.time()-t:.1f}s")
