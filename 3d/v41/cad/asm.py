"""Montaj: parcalari dunya konumuna koyar. IPD, catal acisi (kaldirma) ve egim parametreli."""
import p41 as P
import sdfk as S

_c = {}


def part(name):
    """onbellekli parca (yerel / nominal konum)."""
    if name not in _c:
        import tube, bridge
        reg = dict(tube.PARTS)
        reg.update(bridge.PARTS)
        for mod in ("mount", "rear", "alin", "bant"):
            reg.update(__import__(mod).PARTS)
        reg.update(__import__("bant").FLAT)
        reg.update(__import__("alin").FLAT)
        reg.update(__import__("mount").FLAT)
        if name.startswith("kask"):
            K_ = __import__("kask")
            reg.update(K_.PARTS)
            reg.update(K_.FLAT)
        fnc, mat = reg[name]
        _c[name] = (fnc(), mat)
    return _c[name]


def place_tube(m, side, ipd):
    """yerel (sol) tup parcasi -> dunya; side=-1 sag (ayna)."""
    m = m.translate([0, P.IPD_NOM / 2, 0])
    m = S.rot_about(m, "x", P.ipd_to_delta(ipd), (0, P.HY, P.HZ))
    return m if side > 0 else S.mirror_y(m)


TUBE = ["kovan", "orta", "siperlik", "tasiyici", "mercek_halka", "ara_halka", "goz_lastigi", "on_lastik", "tup_kapak"]
FIXED = ["cekirdek", "ped", "topuz", "topuz_sol", "kablo_bandi", "bant_ic_kapak", "sag_kanat", "ust_baglanti", "yuva_tapa"]


def front(ipd=64.0, phase=2, comps=True, bridge=True):
    sc = []
    for s in ((-1,) if phase == 1 else (1, -1)):
        for k in TUBE:
            m, mat = part(k)
            sc.append((place_tube(m, s, ipd), mat, f"{k}_{'L' if s > 0 else 'R'}"))
        if comps:
            sc.append((place_tube(S.m_cyl((P.X_LENS_FL, 0, 0), (P.X_LENS_F, 0, 0), 15) - S.m_cyl((P.X_LENS_F - 1.5, 0, 0), (P.X_LENS_F + 1, 0, 0), 12.5), s, ipd), "lens", f"lens_{s}"))
            sc.append((place_tube(S.m_cyl((P.X_LENS_F - 1.6, 0, 0), (P.X_LENS_F - 1.0, 0, 0), 12.4), s, ipd), "glass", f"cam_{s}"))
            sc.append((place_tube(S.m_cyl((-1.5, 0, 0), (1.0, 0, 0), 16.9), s, ipd), "glass", f"mercek_{s}"))
    if bridge:
        for k in ("kopru_govde", "kopru_kapak", "yuz_maske", "tac"):
            m, mat = part(k)
            sc.append((m, mat, k))
        if phase == 1:
            m, mat = part("kor_gobek")
            sc.append((m, mat, "kor_gobek"))
        if comps:
            sc.append((S.m_cyl((P.IR_X1 - 1.0, 0, P.IR_Z), (P.IR_X1, 0, P.IR_Z), 9.9), "glass", "ir_cam"))
            sc.append((S.m_cyl((P.CROWN_X + 8.4, 0, P.CROWN_TOP - 1.6), (P.CROWN_X + 8.4, 0, P.CROWN_TOP - 0.1), 0.95), "accent", "nokta"))
    return sc


def mount(phase=2, lift=0.0, tilt=0.0):
    """catal + cekirdek + bantlar + topuz."""
    import mount as M
    fx, sc = [], []
    for k in ("catal", "catal_kapak"):
        m, mat = part(k)
        sc.append((m, mat, k))
    for s in (1, -1):
        sc.append((M.plug_at(s), "tpu", f"tapa_{s}"))
    for k in FIXED:
        m, mat = part(k)
        fx.append((m, mat, k))
    return sc, fx


def lifted(m, lift):
    return S.rot_about(m, "y", -lift, (P.PU[0], 0, P.PU[1])) if lift else m


def front_mounted(ipd=64.0, phase=2, lift=0.0, comps=True):
    mv, fx = mount(phase)
    sc = [(lifted(m, lift), mat, n) for m, mat, n in front(ipd, phase, comps) + mv]
    return sc + fx


def rear_world(names=None, comps=False):
    """arka modul parcalari dunya konumunda."""
    import rear as RR
    out = []
    for k in RR.PARTS:
        if names and k not in names:
            continue
        m, mat = part(k)
        out.append((RR.world(m), mat, k))
    return out


def straps():
    import gorsel as G
    import bant as BN
    if "straps" not in _c:
        _c["straps"] = [(BN.strap_right(), "strap", "kayis_sag"), (G.top_strap()[0], "strap", "tepe")]
    return _c["straps"]


def system(ipd=64.0, phase=2, lift=0.0, head=True):
    import gorsel as G
    sc = front_mounted(ipd, phase, lift) + rear_world() + straps()
    if head:
        sc.append((G.head_mesh(), "skin", "kafa"))
    return sc
