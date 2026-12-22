"""v4.1 montajini SolidWorks icin parca parca yazar (~4 dk).

    python3 solidworks/parca_cikar.py CIKTI_KLASORU [incelik=0.6]

Cikan: stl/ (her parca dunya konumunda), parcalar.txt (ad|r|g|b|saydam|grup), patlat.txt ve arka_acik.txt (ad|dx|dy|dz, mm).
Eksenler SolidWorks'unku: X = sol, Y = yukari, Z = one. Sonrasi nvg_montaj.swb ve nvg_goruntu.swb'de, bkz. OKU.md.
"""
import os, sys, time
CIKTI = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "NVG_v41_SolidWorks")
os.environ["V41_FINE"] = sys.argv[2] if len(sys.argv) > 2 else "0.6"
CAD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CAD); os.chdir(CAD)
import numpy as np, trimesh
import goruntuler as GN, asm as A, komp as K, rear as RR, gorsel as G, sdfk as S, p41 as P

IPD, TOL, t0, liste = 64.0, 0.015, time.time(), []
os.makedirs(os.path.join(CIKTI, "stl"), exist_ok=True)
for d in ("parca", "goruntu"): os.makedirs(os.path.join(CIKTI, d), exist_ok=True)

RENK = dict(metal=(.45, .46, .48), metal_dark=(.34, .35, .37), tpu=(.09, .09, .10), glass=(.10, .16, .24), lens=(.11, .11, .12), steel=(.68, .69, .71),
            vida=(.13, .13, .14), pcb=(.05, .36, .17), board=(.10, .27, .55), batt=(.74, .75, .78), wire=(.16, .16, .17), bant=(.06, .06, .06),
            black=(.08, .08, .09), accent=(.90, .45, .10), strap=(.13, .13, .14), skin=(.80, .76, .72))
KOD = dict(kovan="T01_kovan", orta="T02_orta_govde", siperlik="T03_siperlik", tasiyici="T04_ekran_tasiyici", mercek_halka="T05_mercek_halkasi",
           ara_halka="T06_ara_halka", goz_lastigi="T07_goz_lastigi", on_lastik="T08_on_lastik", tup_kapak="T09_tup_kapagi",
           kopru_govde="B01_kopru_govde", kopru_kapak="B02_kopru_kapak", yuz_maske="B03_yuz_maskesi", tac="B04_tac",
           catal="C01_catal", catal_kapak="C02_catal_kapagi", cekirdek="C03_cekirdek", ped="C04_alin_pedi", topuz="C05_topuz_sag", topuz_sol="C05_topuz_sol",
           kablo_bandi="C07_kablo_bandi", bant_ic_kapak="C08_bant_ic_kapagi", sag_kanat="C09_yan_kanat", ust_baglanti="C10_tepe_baglantisi", yuva_tapa="C11_yuva_tapasi",
           arka_taban="R02_ic_sasi", arka_kabuk="R01_arka_kabuk", batarya_kapagi="R03_batarya_kapagi", usb_tapa="R05_USB_tapasi",
           yastik_sol_ust="R04a_yastik", yastik_sol_alt="R04b_yastik", yastik_sag_ust="R04c_yastik", yastik_sag_alt="R04d_yastik")
YAN = {"L": "SOL", "R": "SAG"}


def ucgen(m):
    if isinstance(m, trimesh.Trimesh): return np.asarray(m.vertices), np.asarray(m.faces)
    q = m.simplify(TOL).to_mesh()
    return np.asarray(q.vert_properties)[:, :3], np.asarray(q.tri_verts)


def yaz(ad, ms, renk, grup="on"):
    buf, n = [], 0
    for m in ms if isinstance(ms, list) else [ms]:
        v, f = ucgen(m)
        if not len(f): continue
        t = v[:, [1, 2, 0]][f].astype("<f4")                       # (x one, y sol, z yukari) -> (X sol, Y yukari, Z one)
        nr = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); boy = np.linalg.norm(nr, axis=1); ok = boy > 1e-9
        d = np.zeros(int(ok.sum()), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
        d["n"], d["v"] = nr[ok] / boy[ok, None], t[ok]
        buf.append(d.tobytes()); n += len(d)
    with open(os.path.join(CIKTI, "stl", ad + ".stl"), "wb") as f:
        f.write(ad.encode("ascii").ljust(80)[:80] + np.uint32(n).tobytes() + b"".join(buf))
    r = RENK[renk]; liste.append(f"{ad}|{r[0]}|{r[1]}|{r[2]}|0.0|{grup}")
    print(f"{time.time() - t0:5.0f} sn  {ad}  {n} ucgen", flush=True)


# basilan parcalar: tupler, kopru, catal, alin plakasi
tapa = []
for m, a, k in A.front_mounted(IPD, 2, 0.0):
    if k.startswith(("lens_", "cam_", "mercek_")) or k == "ir_cam": continue
    if k.startswith("tapa_"): tapa.append(m); continue
    if k == "nokta": yaz("tac_isareti", m, "accent"); continue
    b, _, y = k.rpartition("_")
    yaz(f"{KOD[b]}_{YAN[y]}" if b in KOD and y in YAN else KOD[k], m, a)
yaz("C06_vida_tapalari", tapa, "tpu")

# satin alinan parcalar, vidalar, kablolar
AD = {"kamera": ("HQ_kamera", "pcb"), "ekran": ("ekran_1_28", "board"), "ekran_fisi": ("ekran_fisi", "black"), "lens": ("lens_6mm", "lens"), "goz_mercegi": ("goz_mercegi", "glass")}
for k, m, a in K.tube_parts():
    for s, y in ((1, "SOL"), (-1, "SAG")): yaz(f"x_{AD[k][0]}_{y}", A.place_tube(m, s, IPD), AD[k][1])
for s, y in ((1, "SOL"), (-1, "SAG")):
    yaz(f"x_lens_cami_{y}", A.place_tube(S.m_cyl((P.X_LENS_F - 2.2, 0, 0), (P.X_LENS_F - 1.4, 0, 0), 11.9), s, IPD), "glass")
for k, m, a in K.bridge_parts(): yaz(f"x_{k}", m, "glass" if k == "tir_lens" else "steel")
yaz("x_vidalar_on", [m for m, *_ in GN.donanim()], "vida")
yaz("x_kablolar", [m for m, *_ in GN.ilmekler()], "bant")

# arka modul, kayis, manken
for m, a, k in A.rear_world(): yaz(KOD[k], m, a, "arka")
for k, m, a in K.rear_parts():
    yaz(f"x_{k}", RR.world(m), {"pi5": "pcb", "hucre": "batt", "sogutucu": "steel", "gpio_yuva": "black", "gpio_teller": "wire", "anahtar": "black"}.get(k, "board"), "arka")
yaz("x_vidalar_arka", [RR.world(h + b) for k, (h, b), *_ in K.rear_screws()], "vida", "arka")
for m, a, k in A.straps(): yaz(f"x_kayis_{'tepe' if k == 'tepe' else 'yan'}", m, "strap", "kayis")
yaz("x_manken", G.head_mesh(1.2), "skin", "manken")

# patlatilmis sol tup (Z boyunca) ve acik arka modul
PATLAT = [("T07_goz_lastigi_SOL", -34), ("T01_kovan_SOL", 0), ("T06_ara_halka_SOL", 72), ("x_goz_mercegi_SOL", 82), ("x_ekran_1_28_SOL", 80), ("x_ekran_fisi_SOL", 80),
          ("T04_ekran_tasiyici_SOL", 96), ("x_HQ_kamera_SOL", 126), ("x_lens_6mm_SOL", 152), ("x_lens_cami_SOL", 152), ("T02_orta_govde_SOL", 228), ("T03_siperlik_SOL", 262), ("T08_on_lastik_SOL", 290)]
patlat = [f"{a}|0|0|{z}" for a, z in PATLAT] + ["T09_tup_kapagi_SOL|0|26|0"]
acik = [f"{s.split('|')[0]}|0|0|{-95 if s.startswith('R01') else 30 if s.startswith('R04') else 0}" for s in liste if s.endswith("|arka") and not s.startswith("x_vidalar")]
for ad, satir in (("parcalar", liste), ("patlat", patlat), ("arka_acik", acik)):
    with open(os.path.join(CIKTI, ad + ".txt"), "w", newline="\r\n", encoding="ascii") as f: f.write("\n".join(satir) + "\n")   # VBA satir sonu olarak CRLF ister
print(f"bitti: {len(liste)} parca, {time.time() - t0:.0f} sn -> {CIKTI}")
