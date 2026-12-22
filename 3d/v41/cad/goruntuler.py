"""Son gorseller (../renders). Kullanim: V41_FINE=0.6 python3 goruntuler.py [taslak] [ad parcasi ...]"""
import math
import sys
import time
import numpy as np
import cv2
import p41 as P
import sdfk as S
import asm as A
import komp as K
import mount as M
import rear as RR
import rend as R
import cables as CB
import kask as KK
import gorsel as G
import ilmek as I
import kablo_gorsel as KG
import mrender as MR

R.MAT["kask"] = MR.mat("satin", (0.40, 0.41, 0.385), 0.55)
R.MAT["cam_acik"] = MR.mat("gloss", (0.16, 0.20, 0.27))
R.MAT["siyah_vida"] = R._pr((0.030, 0.030, 0.032), 0.75, 0.38)                  # siyah oksit vida ve pul (malzeme listesindeki gibi)
R.MAT["bant"] = MR.mat("satin", (0.016, 0.016, 0.017), 0.70)                       # siyah asetat bant: ilmek boyunca kablolarin ustunde
BOX = lambda *a: S.m_box(*a)


def donanim(ipd=64.0, phase=2, lift=0.0):
    """gorunen vidalar, pullar, somunlar"""
    o = []
    for s in ((-1,) if phase == 1 else (1, -1)):
        o += [(A.place_tube(h + b, s, ipd), "steel", k) for k, (h, b), *_ in K.tube_screws()]
    for s in (1, -1):
        hw, sc = K.hinge_hw(s)
        o += [(m, "steel", k) for k, m, _ in hw] + [(h + b, "steel", k) for k, (h, b), *_ in sc]
    hw, sc = K.fork_hw()
    fx = [(m, "steel", k) for k, m, _ in hw if k.startswith(("M5_genis_dis", "M5_konik_ust", "M5_somun_ust"))]
    o += [(m, "steel", k) for k, m, _ in hw if not k.startswith(("M5_genis_dis", "M5_konik_ust", "M5_somun_ust"))] + [(h + b, "steel", k) for k, (h, b), *_ in sc]
    return [(A.lifted(m, lift), a, k) for m, a, k in o] + fx


def on(ipd=64.0, phase=2, lift=0.0):
    sc = A.front_mounted(ipd, phase, lift) + donanim(ipd, phase, lift)
    if phase == 1:
        sc.append((A.part("pencere_tapa")[0], "tpu", "pencere_tapa"))
    if lift:
        sc = [o for o in sc if o[2] != "catal_kapak"]
        lid = A.part("catal_kapak")[0] ^ BOX(-60, 60, -30, 30, 0, 120)
        g = M.HEAD_G
        cut = S.m_prism([tuple(M.ept(a, b, g)) for a, b in ((-5, -8), (g.FL0 + 0.05, -8), (g.FL0 + 0.05, 14), (-5, 14))], "y", -30, 30)
        sc.append((A.lifted(lid ^ cut, lift), "tpu", "catal_kapak"))
        f, _ = I.egri(lift, False, "dil")
        ds = np.r_[0, np.cumsum(np.linalg.norm(np.diff(f, axis=0), axis=1))]
        Y = np.array([0, 1.0, 0])
        dil = S.mf.Manifold.batch_boolean([CB.ribbon([np.array([x, 0.0, z]) for x, z in f[i:i + 2]], Y, 2 * float(M._flap_w(np.array([(ds[i] + ds[i + 1]) / 2]))[0]), M.FLAP_T) for i in range(len(f) - 1)], S.mf.OpType.Add)
        sc.append((dil, "tpu", "dil"))
    return sc


def arka(shell=True):
    sc = A.rear_world()
    if not shell:
        sc = [o for o in sc if o[2] != "arka_kabuk"]
    sc += [(RR.world(m), a, k) for k, m, a in K.rear_parts() if shell is False or k in ("anahtar", "sarj_karti")]
    sc += [(RR.world(h + b), "steel", k) for k, (h, b), *_ in K.rear_screws()]
    return sc


def siyah(L):
    """urun gorseli: vidalar siyah oksit."""
    return [(m, "siyah_vida" if a == "steel" else a, k) for m, a, k in L]


def ilmekler(ipd=64.0, phase=2, lift=0.0, kask=False):
    """kablolar urun gorsellerinde de GERCEKTE nasilsa oyle durur: acikta kalan ilmek siyah bantla sarili, gerisi parcalarin icinde."""
    if not lift:
        L = KG.hepsi(ipd, kask=kask)
        L = [o for o in L if phase == 2 or "_L_" not in o[2]]
        if kask:
            ag = BOX(-9, 60, -20, 20, 30, 92)                              # kaskta bant, kablo C07'nin icine girene kadar surer
            uc = ("ffc_L_4", "ffc_R_4", "tel_4", "ffc_L_5", "ffc_R_5", "tel_5")
            L = [q for m, a, k in L for q in ([(m ^ ag, "bant", k), (m - ag, a, k)] if k in uc else [(m, a, k)])]
            L = [o for o in L if not o[0].is_empty()]
        return [(m, "bant" if k in ("ffc_L_2", "ffc_R_2", "ffc_L_3", "ffc_R_3", "tel_2", "tel_3", "ffc_L_7", "ffc_R_7") else a, k) for m, a, k in L]
    p, _ = I.egri(lift, kask, "serit")
    p = np.array(p)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    n = np.c_[-t[:, 1], t[:, 0]]
    Y = np.array([0, 1.0, 0])
    f = lambda o: [np.array([x, 0.0, z]) for x, z in p + n * o]
    return [(CB.ribbon(f(0.0), Y, 16.2, 1.0), "bant", "ilmek_serit"), (CB.ribbon(f(1.4), Y, 11.9, 1.9), "bant", "ilmek_tel")]


def kafada(ipd=64.0, phase=2, lift=0.0):
    return siyah(on(ipd, phase, lift) + arka()) + ilmekler(ipd, phase, lift) + A.straps() + [(G.head_mesh(1.2), "skin", "kafa")]


def kablolar(ipd=64.0):
    return KG.hepsi(ipd)


def kaskta():
    g, T = KK.geo(), KK.pose()
    d = [g.PU[0] - P.PU[0], 0, g.PU[1] - P.PU[1]]
    sc = A.front(64.0, 2, True) + [(A.part("kask_catal")[0], "metal", "catal"), (A.part("kask_catal_kapak")[0], "tpu", "kapak")] + [(M.plug_at(s), "tpu", "tapa") for s in (1, -1)]
    for m, a, k in donanim():
        if k.startswith(("M5_genis_dis", "M5_konik_ust", "M5_somun_ust", "M3x12")):
            m = m.transform(T)
        elif k.startswith(("M5x20", "M5_genis_ic")):
            m = m.translate(d)
        sc.append((m, a, k))
    for k in ("cekirdek", "topuz", "topuz_sol", "sag_kanat"):
        sc.append((A.part(k)[0].transform(T), A.part(k)[1], k))
    sc += [(S.mirror_y(A.part("sag_kanat")[0]).transform(T), "tpu", "sol_kanat"), (KK.pad(), "tpu", "ped"), (KK.front_hook("M").transform(T), "metal_dark", "kanca"), (KK.band(), "tpu", "bant"), (KK.cover(), "tpu", "bant_ic_kapak")]
    sc += [(KK.place_module(A.part(k)[0]), A.part(k)[1], k) for k in RR.PARTS]
    sc += [(KK.place_module(m), a, k) for k, m, a in K.rear_parts() if k in ("anahtar", "sarj_karti")] + [(KK.place_module(h + b), "steel", k) for k, (h, b), *_ in K.rear_screws()]
    st, pe, te, ne = KK.rear_strap()
    # arka kanca: kayisin ucunda, kask kenarini kavrar (yerel x = kask icine dogru, z = kayis boyunca yukari)
    z = -te / np.linalg.norm(te)
    x = -ne / np.linalg.norm(ne)
    y = np.cross(z, x)
    o = pe - z * 20.0 + ne * 0.6
    sc += [(KK.strap_hook("M").transform(np.c_[x, y, z, o]), "metal_dark", "arka_kanca"), (st, "strap", "kayis")]
    return siyah(sc) + ilmekler(kask=True) + [(KK.helmet_mesh(1.1), "kask", "kask"), (G.head_mesh(1.2), "skin", "kafa")]


def patlat():
    """tup, montaj sirasiyla acilmis (yerel cerceve, sol tup)."""
    tp = {k: (m, a) for k, m, a in K.tube_parts()}
    p = lambda k: A.part(k)
    L = [("goz_lastigi", p("goz_lastigi"), -34), ("kovan", p("kovan"), 0), ("ara_halka", p("ara_halka"), 72), ("goz_mercegi", (tp["goz_mercegi"][0], "cam_acik"), 80), ("mercek_halka", p("mercek_halka"), 88),
         ("ekran", tp["ekran"], 74), ("tasiyici", p("tasiyici"), 86), ("kamera", tp["kamera"], 112), ("lens", tp["lens"], 128), ("orta", p("orta"), 164), ("siperlik", p("siperlik"), 188), ("on_lastik", p("on_lastik"), 206)]
    sc = [(m.translate([dx, 0, 0]), a, k) for k, (m, a), dx in L]
    sc += [((h + b).translate([97 if k.startswith("M2x4") else 60, 0, 0]), "steel", k) for k, (h, b), *_ in K.tube_screws() if not k.startswith("M3")]
    sc += [((h + b).translate([0, 0, -20]), "steel", k) for k, (h, b), *_ in K.tube_screws() if k.startswith("M3")]
    sc.append((p("tup_kapak")[0].translate([0, 0, 24]), p("tup_kapak")[1], "tup_kapak"))
    return sc


def kesit():
    """sol tup, eksen duzleminden kesik (yerel)."""
    h = BOX(-60, 140, 0, 60, -60, 60)
    p = lambda k: A.part(k)
    tp = {k: (m, a) for k, m, a in K.tube_parts()}
    sc = [(p(k)[0] ^ h, p(k)[1], k) for k in A.TUBE]
    sc += [(tp[k][0] ^ h, a, k) for k, a in (("kamera", "pcb"), ("ekran", "board"), ("goz_mercegi", "cam_acik"))]
    ln = tp["lens"][0] + S.m_cyl((P.X_LENS_F - 9, 0, 0), (P.X_LENS_F - 5, 0, 0), 12.5) + S.m_cyl((P.X_LENS_FL + 3, 0, 0), (P.X_LENS_FL + 6, 0, 0), 11)
    ln = ln - S.m_cyl((P.X_LENS_FL + 6, 0, 0), (P.X_LENS_F - 9, 0, 0), 11.5)
    sc.append((ln ^ h, "lens", "lens"))
    sc.append((S.m_cyl((P.X_LCD_PCB_B - 3.4, 0, 0), (P.X_GLASS + 0.05, 0, 0), P.LCD_ACTIVE_R) ^ h, "screen", "goruntu"))
    return sc


def yuvalar():
    """evrensel cekirdek: dort ayni yuva, takilan parcalar biraz acilmis (kafa tarafindan)."""
    near = BOX(-120, 40, -78, 78, -40, 130)
    sc = [(A.part("cekirdek")[0], "metal", "cekirdek"), (A.part("ped")[0].translate([-46, 0, 0]), "tpu", "ped")]
    sc += [((A.part("kablo_bandi")[0] ^ near).translate([-14, 14, 0]), "tpu", "bant"), (A.part("sag_kanat")[0].translate([-14, -14, 0]), "tpu", "kanat"), (A.part("ust_baglanti")[0].translate([-14, 0, 12]), "tpu", "ust")]
    sc.append((KK.front_hook("M").translate([-14, 0, -14]), "metal_dark", "kanca"))
    sc.append((A.part("yuva_tapa")[0].translate([-34, 26, -20]), "tpu", "yuva_tapa"))                 # kafada alt yuvayi kapatan tapa
    return sc


W = lambda *v: (RR.to_world([list(map(float, v))])[0] - RR.to_world([[0.0, 0, 0]])[0])
C = lambda *v: RR.to_world([list(map(float, v))])[0]


def liste():
    kd = {}

    def al(k, f):
        if k not in kd:
            kd[k] = f()
        return kd[k]
    hero = lambda: al("on", lambda: siyah(on()) + [o for o in ilmekler() if not o[2].endswith(("_4", "_5", "_6", "_7", "_8"))])
    kafa = lambda: al("kafa", kafada)
    ks = lambda: al("kask", kaskta)
    yakin = lambda: [o for o in hero() if o[2] not in ("kablo_bandi", "bant_ic_kapak", "sag_kanat", "ust_baglanti")]
    ort = ("kopru_kapak", "tac", "catal_kapak", "tup_kapak_L", "tup_kapak_R", "yuz_maske", "nokta", "ir_cam")
    acik = lambda: [o for o in on() if o[2] not in ort] + kablolar()
    near = BOX(-78, 200, -80, 80, -60, 140)
    kes = lambda L: [((m ^ near) if k in ("kablo_bandi", "bant_ic_kapak", "sag_kanat") or a in ("ffc", "wire") else m, a, k) for m, a, k in L]
    dolu = lambda L: [o for o in L if not (hasattr(o[0], "is_empty") and o[0].is_empty())]
    ped_yok = lambda: dolu(kes([o for o in on() if o[2] not in ("ped", "bant_ic_kapak")] + kablolar()))
    goz = lambda: dolu(kes(hero()))
    B = (1800, 1300)
    return [
        ("01_kafada_on", kafa, (1, 0.75, 0.25), B, {}),
        ("02_kafada_yan", kafa, (0.04, 1, 0.05), B, {}),
        ("03_kafada_arka", kafa, (-1, 0.72, 0.28), B, {}),
        ("04_kafada_onden", kafa, (1, 0.0, 0.06), B, {}),
        ("05_kaldirilmis", lambda: kafada(lift=105.0), (0.9, 0.95, 0.22), B, {}),
        ("06_on_birim", hero, (1, 0.62, 0.36), B, {}),
        ("07_tirtik_yakin", yakin, (0.75, 0.75, 0.62), B, dict(target=(12, 6, 52), dist=235)),
        ("08_goz_tarafi", goz, (-1, 0.42, 0.30), B, {}),
        ("09_tup_patlatilmis", patlat, (0.32, -1, 0.42), (2400, 900), {}),
        ("10_tup_kesiti", kesit, (0.12, -1, 0.10), (2000, 950), {}),
        ("11_kablo_yolu_ustten", acik, (0.35, 0.62, 1), B, dict(target=(18, 6, 42), dist=330)),
        ("12_kablo_yolu_kafa_tarafi", ped_yok, (-1, -0.30, 0.34), B, dict(target=(-20, 8, 52), dist=300)),
        ("13_arka_modul_acik", lambda: arka(False) + [o for o in on() if o[2] in ("kablo_bandi", "sag_kanat")] + [o for o in kablolar() if o[2] in ("ffc_L_5", "ffc_L_6", "ffc_L_7", "ffc_R_5", "ffc_R_6", "ffc_R_7", "tel_5", "tel_6", "tel_7")], tuple(W(-0.15, 0.35, 1)), B, dict(target=tuple(C(0, 0, 4)), dist=392)),
        ("14_arka_modul_kafa_tarafi", lambda: siyah(arka()), tuple(W(0.25, 0.25, -1)), B, {}),
        ("15_faz1_tek_tup", lambda: kafada(phase=1), (1, -0.72, 0.25), B, {}),
        ("16_evrensel_cekirdek", yuvalar, (-1, 0.45, 0.35), B, {}),
        ("17_kaskta_on", ks, (1, 0.75, 0.25), B, {}),
        ("18_kaskta_yan", ks, (0.05, 1, 0.08), B, {}),
        ("19_kaskta_arka", ks, (-1, 0.75, 0.42), B, {}),
    ]


def main(a):
    tas = "taslak" in a
    pat = [x for x in a if x != "taslak"]
    t = time.time()
    for n, f, d, sz, kw in liste():
        if pat and not any(x in n for x in pat):
            continue
        sz = (sz[0] // 2, sz[1] // 2) if tas else sz
        p, _, _ = R.render(f(), n, d, size=sz, spp=36 if tas else 110, out="/tmp/taslak" if tas else None, **kw)
        im = cv2.imread(p)
        cv2.imwrite(p, cv2.fastNlMeansDenoisingColored(im, None, 2.2, 2.2, 5, 15))
        print(n, round(time.time() - t), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
