"""STL (baski yonunde) + 3MF montaj + liste. Calistir: V41_FINE=0.72 python3 export.py"""
import json
import os
import subprocess
import sys
import numpy as np
import trimesh
import p41 as P
import sdfk as S
import asm as A
import tube as T
import kask as KK
import chk_print as CP
import coupons as CO
import mass as MS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
OUT = os.path.join(ROOT, "stl")
L, RR_ = lambda m: m, S.mirror_y

# (dosya, uretici, yon, malzeme, adet Faz1, adet toplam, not)
o = CP.ORIENT
p = lambda k: (lambda: A.part(k)[0])
TABLE = [
    ("T01_kovan_SAG", lambda: S.mirror_y(A.part("kovan")[0]), o["kovan"][0], "PLA", 1, 1),
    ("T01_kovan_SOL", p("kovan"), o["kovan"][0], "PLA", 0, 1),
    ("T02_orta_govde_SAG", lambda: S.mirror_y(A.part("orta")[0]), o["orta"][0], "PLA", 1, 1),
    ("T02_orta_govde_SOL", p("orta"), o["orta"][0], "PLA", 0, 1),
    ("T03_siperlik", p("siperlik"), o["siperlik"][0], "PLA", 1, 2),
    ("T04_ekran_tasiyici", p("tasiyici"), o["tasiyici"][0], "PLA", 1, 2),
    ("T05_mercek_halkasi", p("mercek_halka"), o["mercek_halka"][0], "PLA", 1, 2),
    ("T06a_ara_halka_0.5", lambda: T.spacer(0.5), (1, 0, 0), "PLA", 1, 2),
    ("T06b_ara_halka_1.0", lambda: T.spacer(1.0), (1, 0, 0), "PLA", 1, 2),
    ("T06c_ara_halka_1.5", lambda: T.spacer(1.5), (1, 0, 0), "PLA", 1, 2),
    ("T06d_ara_halka_2.0", lambda: T.spacer(2.0), (1, 0, 0), "PLA", 1, 2),
    ("T07_goz_lastigi_TPU", p("goz_lastigi"), o["goz_lastigi"][0], "TPU", 1, 2),
    ("T08_on_lastik_TPU", p("on_lastik"), o["on_lastik"][0], "TPU", 1, 2),
    ("T09_tup_kapagi_SAG", lambda: S.mirror_y(A.part("tup_kapak")[0]), o["tup_kapak"][0], "PLA", 1, 1),
    ("T09_tup_kapagi_SOL", p("tup_kapak"), o["tup_kapak"][0], "PLA", 0, 1),
    ("B01_kopru_govde", p("kopru_govde"), o["kopru_govde"][0], "PLA", 1, 1),
    ("B02_kopru_kapak", p("kopru_kapak"), o["kopru_kapak"][0], "PLA", 1, 1),
    ("B03_yuz_maskesi_TPU", p("yuz_maske"), o["yuz_maske"][0], "TPU", 1, 1),
    ("B04_tac", p("tac"), o["tac"][0], "PLA", 1, 1),
    ("B05_IR_takozu", p("ir_tutucu"), o["ir_tutucu"][0], "PLA", 1, 1),
    ("B06_kor_gobek_FAZ1", p("kor_gobek"), o["kor_gobek"][0], "PLA", 1, 0),
    ("B07_pencere_tapasi_FAZ1_TPU", p("pencere_tapa"), o["pencere_tapa"][0], "TPU", 1, 0),
    ("C01_catal", p("catal"), o["catal"][0], "PLA", 1, 1),
    ("C02_catal_kapagi_TPU", p("catal_kapak_duz"), o["catal_kapak_duz"][0], "TPU", 1, 1),
    ("C03_cekirdek", p("cekirdek"), o["cekirdek"][0], "PLA", 1, 1),
    ("C04_alin_pedi_TPU", p("ped_duz"), o["ped_duz"][0], "TPU", 1, 1),
    ("C05_topuz", p("topuz"), o["topuz"][0], "PLA", 2, 2),
    ("C06_vida_tapasi_TPU", p("tapa"), o["tapa"][0], "TPU", 2, 2),
    ("C07_kablo_bandi_TPU", p("kablo_bandi_duz"), o["kablo_bandi_duz"][0], "TPU", 1, 1),
    ("C08_bant_ic_kapagi_TPU", p("bant_ic_kapak_duz"), o["bant_ic_kapak_duz"][0], "TPU", 1, 1),
    ("C09_yan_kanat_TPU", p("sag_kanat_duz"), o["sag_kanat_duz"][0], "TPU", 1, 1),
    ("C10_tepe_baglantisi_TPU", p("ust_baglanti_duz"), o["ust_baglanti_duz"][0], "TPU", 1, 1),
    ("C11_yuva_tapasi_TPU", p("yuva_tapa_duz"), o["yuva_tapa_duz"][0], "TPU", 1, 1),
    ("R01_arka_kabuk", p("arka_kabuk"), o["arka_kabuk"][0], "PLA", 1, 1),
    ("R02_ic_sasi", p("arka_taban"), o["arka_taban"][0], "PETG/PLA", 1, 1),
    ("R03_batarya_kapagi", p("batarya_kapagi"), o["batarya_kapagi"][0], "PETG/PLA", 1, 1),
    ("R04a_yastik_sol_ust_TPU", p("yastik_sol_ust"), o["yastik_sol_ust"][0], "TPU", 1, 1),
    ("R04b_yastik_sol_alt_TPU", p("yastik_sol_alt"), o["yastik_sol_alt"][0], "TPU", 1, 1),
    ("R04c_yastik_sag_ust_TPU", p("yastik_sag_ust"), o["yastik_sag_ust"][0], "TPU", 1, 1),
    ("R04d_yastik_sag_alt_TPU", p("yastik_sag_alt"), o["yastik_sag_alt"][0], "TPU", 1, 1),
    ("R05_USB_tapasi_TPU", p("usb_tapa"), o["usb_tapa"][0], "TPU", 1, 1),
]
KASK = [
    ("K01_kask_pedi_TPU", p("kask_ped_duz"), o["kask_ped_duz"][0], "TPU", 1, 1),
    ("K02A_uzun_catal", p("kask_catal"), o["kask_catal"][0], "PLA", 1, 1),
    ("K03A_uzun_catal_kapagi_TPU", p("kask_catal_kapak_duz"), o["kask_catal_kapak_duz"][0], "TPU", 1, 1),
    *[(f"K04{k}_on_kanca_agiz{int(KK.HOOK[k])}_inis{int(d)}", (lambda k=k, d=d: KK.front_hook(k, d)), o["kask_kanca_on"][0], "PLA", int(k == "M" and d == 6), int(k == "M" and d == 6)) for k in "SML" for d in KK.INIS],
    *[(f"K05{k}_arka_kanca_agiz{int(KK.HOOK[k])}", (lambda k=k: KK.strap_hook(k)), o["kask_kanca_arka"][0], "PLA", int(k == "M"), int(k == "M")) for k in "SML"],
]
# yuksek kenarli kasklar (on kenar goz bebeginden 49-56 mm yukarida): V41_KASK_DZ=27 ile ayni kod, ayri calistirma
KASK_U = [("K02B_uzun_catal_yuksek", p("kask_catal"), o["kask_catal"][0], "PLA", 0, 0),
          ("K03B_uzun_catal_kapagi_yuksek_TPU", p("kask_catal_kapak_duz"), o["kask_catal_kapak_duz"][0], "TPU", 0, 0)]


def clean(m):
    """STL'de kose noktalari konuma gore birlesir: sifir alanli yuzleri ve ikiz (zit) yuz ciftlerini ayikla."""
    t = S.to_t(m)
    v = np.round(t.vertices, 4)
    u, inv = np.unique(v, axis=0, return_inverse=True)
    f = inv.reshape(-1)[t.faces]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    for _ in range(3):
        k = np.sort(f, axis=1)
        _, iv, c = np.unique(k, axis=0, return_inverse=True, return_counts=True)
        iv = iv.reshape(-1)
        dup = c[iv] > 1
        if not dup.any():
            break
        keep = ~dup
        for g in np.unique(iv[dup]):                       # tek sayida ise birini tut
            q = np.where(iv == g)[0]
            if len(q) % 2:
                keep[q[0]] = True
        f = f[keep]
    r = trimesh.Trimesh(u, f, process=False)
    r.remove_unreferenced_vertices()
    return r


def save(m, path):
    t = clean(m)
    if not t.is_watertight:
        for tol in (0.004, 0.008, 0.015):
            q = clean(m.simplify(tol))
            if q.is_watertight:
                t = q
                break
    t.export(path)
    return t


def gate(t):
    b = t.bounds[1] - t.bounds[0]
    return {"su_gecirmez": bool(t.is_watertight), "yonler": bool(t.is_winding_consistent), "govde": int(t.body_count), "hacim_cm3": round(float(t.volume) / 1000, 3),
            "olcu": [round(float(x), 1) for x in b], "ucgen": int(len(t.faces))}


def main(yuksek=False):
    os.makedirs(OUT, exist_ok=True)
    rows, bad = [], []
    os.makedirs(os.path.join(OUT, "kask"), exist_ok=True)
    for name, fn, up, mat, n1, n2 in ([] if yuksek else TABLE) + [("kask/" + r[0],) + r[1:] for r in (KASK_U if yuksek else KASK)]:
        m = fn()
        b, _ = CP.to_bed(m, up)
        t = save(b, os.path.join(OUT, name + ".stl"))
        g = gate(t)
        rho = 1.21e-3 if mat == "TPU" else 1.24e-3
        gr = m.volume() * rho * (0.32 if "yastik" in name else MS.frac(m))
        rows.append({"dosya": name + ".stl", "malzeme": mat, "adet_faz1": n1, "adet_faz2": n2, "gram": round(gr, 1), **g})
        ok = g["su_gecirmez"] and g["yonler"] and g["govde"] == 1 and max(g["olcu"]) < 250
        if not ok:
            bad.append(name)
        print(f"{name:32s} {mat:8s} {n1}/{n2} {gr:5.1f} g {g['olcu']} {g['ucgen']:7d} {'TAMAM' if ok else 'HATA ' + str(g)}", flush=True)
    if yuksek:
        json.dump({"rows": rows, "bad": bad}, open(os.path.join(ROOT, "_work", "yuksek.json"), "w"), ensure_ascii=False)
        return
    subprocess.run([sys.executable, os.path.abspath(__file__), "yuksek"], env={**os.environ, "V41_KASK_DZ": "27"}, check=True)
    y = json.load(open(os.path.join(ROOT, "_work", "yuksek.json")))
    rows += y["rows"]
    bad += y["bad"]
    co = os.path.join(OUT, "kuponlar")
    os.makedirs(co, exist_ok=True)
    for name, (fn, mat, up) in CO.PARTS.items():
        b, _ = CP.to_bed(fn(), up)
        t = save(b, os.path.join(co, name + ".stl"))
        g = gate(t)
        ok = g["su_gecirmez"] and g["govde"] == 1
        if not ok:
            bad.append(name)
        rows.append({"dosya": "kuponlar/" + name + ".stl", "malzeme": "PLA", "adet_faz1": 1, "adet_faz2": 1, "gram": round(b.volume() * 1.24e-3, 1), **g})
        print(f"{name:32s} kupon {b.volume()*1.24e-3:5.1f} g {g['olcu']} {'TAMAM' if ok else 'HATA ' + str(g)}", flush=True)
    json.dump(rows, open(os.path.join(ROOT, "stl", "liste.json"), "w"), indent=1, ensure_ascii=False)
    print("HATALI:", bad)


if __name__ == "__main__":
    main("yuksek" in sys.argv[1:])
