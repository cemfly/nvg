"""Montaj ciktisi: her basili STL'nin montajdaki yeri (4x4), baski disi (egrilmis) TPU parcalarin takili hali, satin alinanlar.
Kullanim: python3 montaj.py <cikti klasoru>   -> montaj.json + bilesen/*.stl"""
import json
import math
import os
import sys
import numpy as np
import p41 as P
import sdfk as S
import asm as A
import komp as K
import rear as RR
import mount as M
import bant as BN
import kask as KK
import cables as CB
import chk_print as CP
import export as EX


def m44(m34):
    return np.vstack([np.asarray(m34, float), [0, 0, 0, 1.0]])


def tube_T(side, ipd=64.0):
    """tup yereli (sag tup icin aynalanmis STL) -> dunya."""
    a = math.radians(P.ipd_to_delta(ipd)) * side
    c, s = math.cos(a), math.sin(a)
    T0 = np.eye(4)
    T0[1, 3] = side * P.IPD_NOM / 2
    R = np.eye(4)
    R[1:3, 1:3] = [[c, -s], [s, c]]
    p = np.array([0, side * P.HY, P.HZ])
    R[:3, 3] = p - R[:3, :3] @ p
    return R @ T0


def bed_T(m, up):
    """parca cercevesi -> tabla (STL) cercevesi."""
    b, R = CP.to_bed(m, up)
    q = m.transform(np.c_[R, np.zeros(3)]).bounding_box()
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [-(q[0] + q[3]) / 2, -(q[1] + q[4]) / 2, -q[2]]
    return T


REAR = lambda: m44(RR._place(RR.origin_x()))


DUZ = ("C02", "C04", "C07", "C08", "C09", "C10")              # duz basilir, takilinca egrilir


def placements(ipd=64.0):
    """dosya -> [(govde grubu, 4x4)]; grup: tup_L, tup_R, kopru, catal, cekirdek, arka"""
    out = {}
    for name, fn, up, mat, n1, n2 in EX.TABLE:
        if name.startswith(DUZ):
            out[name] = None                              # duz basilir, takilinca egrilir
            continue
        m = fn()
        Bi = np.linalg.inv(bed_T(m, up))
        if name.startswith("T"):
            L, R_ = ("tup_L", tube_T(1, ipd) @ Bi), ("tup_R", tube_T(-1, ipd) @ Bi)
            out[name] = [R_] if "_SAG" in name else ([L] if "_SOL" in name else [L, R_])
            if name.startswith("T06") and "1.5" not in name:
                out[name] = []                            # yedek kalinliklar
        elif name.startswith("B"):
            out[name] = [("kopru", Bi)] if "FAZ1" not in name else [("faz1", Bi)]
        elif name.startswith("C06"):
            a = m44(np.c_[np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float), [P.PL[0], P.ARM_Y[1] - 1.35, P.PL[1]]])
            b = m44(np.c_[np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float), [P.PL[0], -(P.ARM_Y[1] - 1.35), P.PL[1]]])
            out[name] = [("catal", Bi), ("catal", b @ np.linalg.inv(a) @ Bi)]
        elif name.startswith("C05"):                                # iki yanda ayni topuz
            z = np.diag([-1.0, -1.0, 1.0, 1.0])
            z[0, 3], z[1, 3] = 2 * P.PU[0], 0.3
            out[name] = [("cekirdek", Bi), ("cekirdek", z @ Bi)]
        elif name.startswith("C"):
            out[name] = [("catal" if name.startswith("C01") else "cekirdek", Bi)]
        else:
            out[name] = [("arka", REAR() @ Bi)]
    return out


def bent():
    """takili (egrilmis) TPU parcalar: [(ad, grup, kati)]"""
    return [(f"{dosya}_takili", grup, A.part(k)[0]) for dosya, grup, k in (
        ("C02_catal_kapagi", "catal", "catal_kapak"), ("C04_alin_pedi", "cekirdek", "ped"), ("C07_kablo_bandi", "kayis", "kablo_bandi"),
        ("C08_bant_ic_kapagi", "kayis", "bant_ic_kapak"), ("C09_yan_kanat", "kayis", "sag_kanat"), ("C10_tepe_baglantisi", "kayis", "ust_baglanti"))]


def bent_kask():
    """kask kipinde yeri / bicimi degisen parcalar (dunya cercevesinde)"""
    T = KK.pose()
    o = [("K01_kask_pedi", "cekirdek", A.part("kask_ped")[0]), ("K03_uzun_catal_kapagi", "catal", A.part("kask_catal_kapak")[0]), ("C07_kablo_bandi_kaskta", "kayis", A.part("kask_bant")[0]),
         ("C08_bant_ic_kapagi_kaskta", "kayis", A.part("kask_bant_kapak")[0])]
    return o + [("C09_yan_kanat_sag", "kayis", A.part("sag_kanat")[0].transform(T)), ("C09_yan_kanat_sol", "kayis", S.mirror_y(A.part("sag_kanat")[0]).transform(T))]


def bought(ipd=64.0):
    """satin alinan parcalar ve baglanti elemanlari: [(ad, grup, malzeme, kati)] dunya cercevesinde"""
    o = []
    for s, n in ((1, "L"), (-1, "R")):
        T = lambda m: A.place_tube(m, s, ipd)
        o += [(f"{k}_{n}", f"tup_{n}", mat, T(m)) for k, m, mat in K.tube_parts() + K.tube_inserts()]
        o += [(f"{k}_{n}", f"tup_{n}", "steel", T(h + b)) for k, (h, b), *_ in K.tube_screws()]
        hw, sc = K.hinge_hw(s)
        o += [(k.replace("_1", "_L").replace("_-1", "_R") if False else k, "kopru", mat, m) for k, m, mat in hw]
        o += [(k, "kopru", "steel", h + b) for k, (h, b), *_ in sc]
    o += [(k, "kopru", mat, m) for k, m, mat in K.bridge_parts()] + [(k, "kopru", "steel", h + b) for k, (h, b), *_ in K.bridge_screws()]
    hw, sc = K.fork_hw()
    o += [(k, "cekirdek" if k.startswith(("M5_genis_dis", "M5_konik_ust", "M5_somun_ust")) else "catal", mat, m) for k, m, mat in hw]
    o += [(k, "catal", "steel", h + b) for k, (h, b), *_ in sc]
    o += [(k, "arka", mat, RR.world(m)) for k, m, mat in K.rear_parts() + K.rear_inserts()]
    o += [(k, "arka", "steel", RR.world(h + b)) for k, (h, b), *_ in K.rear_screws()]
    o += [(k, "kablo", "ffc", m) for k, m in CB.solids(ipd)] + [(k, "kablo", "wire", m) for k, m in CB.wire_solids(ipd)]
    return o


def main(out):
    os.makedirs(os.path.join(out, "bilesen"), exist_ok=True)
    pl = placements()
    rows = []
    for name, fn, up, mat, n1, n2 in EX.TABLE:
        rows.append({"stl": f"stl/{name}.stl", "malzeme": mat, "adet_faz1": n1, "adet_faz2": n2,
                     "yerlesim": None if pl[name] is None else [{"grup": g, "T": np.round(T, 6).tolist()} for g, T in pl[name]]})
    # kask kipi: cekirdek grubu ve arka modul baska yere tasinir; uzun catal ve on kanca eklenir
    Th, Tm, Rw = m44(KK.pose()), m44(KK.module_pose()), REAR()
    kask = {"cekirdek_grubu_T": np.round(Th, 6).tolist(), "arka_grubu_T": np.round(Tm @ np.linalg.inv(Rw), 6).tolist(), "ust_mafsal": [KK.geo().PU[0], 0, KK.geo().PU[1]], "basili": []}
    for name, fn, up, mat, n1, n2 in EX.KASK:
        if name.startswith("K02"):
            kask["basili"].append({"stl": f"stl/kask/{name}.stl", "grup": "catal", "T": np.round(np.linalg.inv(bed_T(fn(), up)), 6).tolist()})
        if name.startswith("K04M"):
            kask["basili"].append({"stl": f"stl/kask/{name}.stl", "grup": "cekirdek", "T": np.round(Th @ np.linalg.inv(bed_T(fn(), up)), 6).tolist()})
    comp = []

    def put(n, g, m, tur, **kw):
        f = n.replace("-1", "R").replace("/", "_")
        EX.save(m, os.path.join(out, "bilesen", f + ".stl"))
        comp.append({"ad": f, "dosya": f"bilesen/{f}.stl", "grup": g, "tur": tur, **kw})
    for n, g, m in bent():
        put(n, g, m, "basili_TPU_takili_hal")
    for n, g, m in bent_kask():
        put(n, g, m, "kask_kipi_basili_TPU_takili_hal")
    for n, g, mat, m in bought():
        put(n, g, m, "kablo" if g == "kablo" else "satin_alinan", malzeme=mat)
    for n, m in KK.cable_solids(64.0):
        put("kask_" + n, "kablo", m, "kask_kipi_kablo")
    ax = {"cerceve": "x ileri (gozden sahneye), y sola, z yukari; mm; orijin iki goz merceginin ortasi", "IPD_nominal": 64,
          "mentese_ekseni": {"yon": [1, 0, 0], "sol": [0, P.HY, P.HZ], "sag": [0, -P.HY, P.HZ]},
          "ipd_acilari_derece": {str(i): round(P.ipd_to_delta(i), 3) for i in (58, 61, 64, 67, 70)},
          "kaldirma_ekseni": {"yon": [0, 1, 0], "nokta": [P.PU[0], 0, P.PU[1]], "aralik_derece": [0, 120], "donen_gruplar": ["tup_L", "tup_R", "kopru", "catal"]},
          "egim_ekseni": {"yon": [0, 1, 0], "nokta": [P.PL[0], 0, P.PL[1]], "aralik_derece": [-15, 15], "donen_gruplar": ["tup_L", "tup_R", "kopru"]}}
    json.dump({"bilgi": ax, "basili": rows, "bilesen": comp, "kask": kask}, open(os.path.join(out, "montaj.json"), "w"), indent=1, ensure_ascii=False)
    print(len(rows), "basili,", len(comp), "bilesen")


if __name__ == "__main__":
    main(sys.argv[1])
