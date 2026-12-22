"""Bambu Studio projeleri: Bambu Lab A1, 0.4 mm nozzle. Tabla dizilimi + parca basina kalite ayari.
Taban ayarlar Bambu'nun kendi A1 profilleridir (github.com/bambulab/BambuStudio, resources/profiles/BBL); yalniz FARK listesindekiler degisir.
Cikti: ../bambu/*.3mf + tabla_*.png + tablalar.json
Kullanim: python3 bambu.py <profil klasoru> [surum]"""
import json
import math
import os
import sys
import zipfile
import numpy as np
import cv2
import trimesh
import chk_print as CP
import export as EX

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
STL, OUT = os.path.join(ROOT, "stl"), os.path.join(ROOT, "bambu")
BED, GAP = 256.0, 1.2                                  # tabla; Bambu Studio'da tablalar 1.2 katli araliklarla dizilir

UP = {**{r[0]: r[2] for r in EX.TABLE}, **{"kask/" + r[0]: r[2] for r in EX.KASK + EX.KASK_U}, **{"kuponlar/" + k: v[2] for k, v in EX.CO.PARTS.items()}}

# ------------------------------------------------------------------ parca basina ayar
# gizli: dikisin (seam) toplanacagi yon, parca cercevesinde. brim mm. destek: agac destek; tabla: yalniz tabladan.
V = lambda *v: np.array(v, float)
PARCA = {
    "T01_kovan_SAG": dict(gizli=V(0, .7, -.7), brim=4), "T01_kovan_SOL": dict(gizli=V(0, -.7, -.7), brim=4),
    "T02_orta_govde_SAG": dict(gizli=V(0, .4, -.9)), "T02_orta_govde_SOL": dict(gizli=V(0, -.4, -.9)),
    "T03_siperlik": dict(gizli=V(0, 0, -1), brim=3), "T09_tup_kapagi_SAG": dict(gizli=V(0, 1, 0), brim=6), "T09_tup_kapagi_SOL": dict(gizli=V(0, -1, 0), brim=6),
    "B01_kopru_govde": dict(gizli=V(-1, 0, 0), destek=True, tabla=False), "B02_kopru_kapak": dict(gizli=V(0, 0, -1), destek=True, tabla=False, brim=6),
    "B04_tac": dict(brim=3), "C01_catal": dict(destek=True, tabla=True, brim=5), "C03_cekirdek": dict(gizli=V(-1, 0, 0), destek=True, tabla=True, brim=5),
    "R01_arka_kabuk": dict(gizli=V(0, 0, -1), destek=True, tabla=False, brim=5), "R02_ic_sasi": dict(gizli=V(0, 0, 1), brim=8, duvar=4, yavas=True), "B07_pencere_tapasi_FAZ1_TPU": dict(brim=3), "C11_yuva_tapasi_TPU": dict(brim=3), "R05_USB_tapasi_TPU": dict(brim=3),
    "kask/K02A_uzun_catal": dict(destek=True, tabla=True, brim=5), "kask/K02B_uzun_catal_yuksek": dict(destek=True, tabla=True, brim=5),
    **{"kask/" + r[0]: dict(duvar=5, brim=5) for r in EX.KASK if r[0].startswith(("K04", "K05"))},
    "R04a_yastik_sol_ust_TPU": dict(duvar=2, dolgu=10), "R04b_yastik_sol_alt_TPU": dict(duvar=2, dolgu=10), "R04c_yastik_sag_ust_TPU": dict(duvar=2, dolgu=10), "R04d_yastik_sag_alt_TPU": dict(duvar=2, dolgu=10),
    "C04_alin_pedi_TPU": dict(duvar=2, dolgu=12), "kask/K01_kask_pedi_TPU": dict(duvar=2, dolgu=12),
    "C07_kablo_bandi_TPU": dict(duvar=4, dolgu=100), "C09_yan_kanat_TPU": dict(duvar=4, dolgu=100), "C10_tepe_baglantisi_TPU": dict(duvar=4, dolgu=100),
}
TUP = lambda s: [(f"T01_kovan_{s}", 1), (f"T02_orta_govde_{s}", 1), ("T03_siperlik", 1), ("T04_ekran_tasiyici", 1), ("T05_mercek_halkasi", 1),
                 ("T06a_ara_halka_0.5", 1), ("T06b_ara_halka_1.0", 1), ("T06c_ara_halka_1.5", 1), ("T06d_ara_halka_2.0", 1), (f"T09_tup_kapagi_{s}", 1)]
K = lambda *n: [("kask/" + a, b) for a, b in n]
PROJE = {
    "NVG41_1_PLA_Metal": ("pla", [
        ("0 Deneme parcalari - once bunu bas", [("kuponlar/" + k, 1) for k in EX.CO.PARTS]),
        ("1 Sag tup (Faz 1)", TUP("SAG") + [("B06_kor_gobek_FAZ1", 1)]),
        ("2 Kopru + catal + cekirdek", [("B01_kopru_govde", 1), ("B02_kopru_kapak", 1), ("C03_cekirdek", 1), ("C01_catal", 1), ("B04_tac", 1), ("B05_IR_takozu", 1), ("C05_topuz", 2)]),
        ("3 Arka kabuk", [("R01_arka_kabuk", 1)]),
        ("4 Ic sasi (PETG varsa bunu ve B05i PETG projesinden bas)", [("R02_ic_sasi", 1), ("R03_batarya_kapagi", 1)]),
        ("5 Sol tup (Faz 2)", TUP("SOL")),
        ("6 Kask takimi (once kaskini olc)", K(("K02A_uzun_catal", 1), ("K04M_on_kanca_agiz19_inis6", 1), ("K05M_arka_kanca_agiz19", 1))),
        ("7 Kask obur boylar (uyani birak, gerisini sil)", K(("K02B_uzun_catal_yuksek", 1), *[(r[0], 1) for r in EX.KASK if r[0].startswith(("K04", "K05")) and r[0] not in ("K04M_on_kanca_agiz19_inis6", "K05M_arka_kanca_agiz19")]))]),
    "NVG41_2_TPU95A": ("tpu", [
        ("1 On unite (Faz 1)", [("T07_goz_lastigi_TPU", 1), ("T08_on_lastik_TPU", 1), ("B03_yuz_maskesi_TPU", 1), ("B07_pencere_tapasi_FAZ1_TPU", 1), ("C02_catal_kapagi_TPU", 1), ("C04_alin_pedi_TPU", 1),
                                ("C06_vida_tapasi_TPU", 2), ("C09_yan_kanat_TPU", 1), ("C10_tepe_baglantisi_TPU", 1), ("C11_yuva_tapasi_TPU", 1), ("R05_USB_tapasi_TPU", 1)]),
        ("2 Kablo bandi + arka yastiklar", [("C07_kablo_bandi_TPU", 1), ("C08_bant_ic_kapagi_TPU", 1), ("R04a_yastik_sol_ust_TPU", 1), ("R04b_yastik_sol_alt_TPU", 1), ("R04c_yastik_sag_ust_TPU", 1), ("R04d_yastik_sag_alt_TPU", 1)]),
        ("3 Sol tup (Faz 2)", [("T07_goz_lastigi_TPU", 1), ("T08_on_lastik_TPU", 1)]),
        ("4 Kask takimi", K(("K01_kask_pedi_TPU", 1), ("K03A_uzun_catal_kapagi_TPU", 1)) + [("C09_yan_kanat_TPU", 1), ("C11_yuva_tapasi_TPU", 1)]),
        ("5 Yuksek kenarli kask (istege bagli)", K(("K03B_uzun_catal_kapagi_yuksek_TPU", 1)))]),
    "NVG41_3_PETG_ic_sasi": ("petg", [("Ic sasi + IR takozu (PETG)", [("R02_ic_sasi", 1), ("R03_batarya_kapagi", 1), ("B05_IR_takozu", 1)])]),
}

# ------------------------------------------------------------------ malzeme basina ayar
YAZICI = "Bambu Lab A1 0.4 nozzle"
MALZEME = {
    "pla": dict(surec="0.12mm High Quality @BBL A1", filament="Bambu PLA Metal @BBL A1", renk="#45413DFF", tip="PLA",
                surec_fark={"wall_loops": "3", "outer_wall_speed": ["45"], "inner_wall_speed": ["110"], "outer_wall_acceleration": ["1500"], "default_acceleration": ["3000"], "sparse_infill_density": "20%",
                            "top_shell_layers": "6", "bottom_shell_layers": "5", "support_top_z_distance": "0.16", "support_bottom_z_distance": "0.16", "support_threshold_angle": "35",
                            "brim_type": "no_brim", "elefant_foot_compensation": "0.12", "small_perimeter_speed": ["40%"], "travel_acceleration": ["6000"]},
                fil_fark={"slow_down_layer_time": ["10"]}),
    "tpu": dict(surec="0.16mm High Quality @BBL A1", filament="Bambu TPU 95A @BBL A1", renk="#161616FF", tip="TPU",
                surec_fark={"wall_loops": "3", "outer_wall_speed": ["30"], "inner_wall_speed": ["40"], "sparse_infill_density": "20%", "sparse_infill_speed": ["45"], "internal_solid_infill_speed": ["40"],
                            "top_surface_speed": ["30"], "initial_layer_speed": ["20"], "initial_layer_infill_speed": ["30"], "travel_speed": ["300"], "reduce_crossing_wall": "1", "brim_type": "no_brim",
                            "default_acceleration": ["2000"], "outer_wall_acceleration": ["1000"], "travel_acceleration": ["4000"], "small_perimeter_speed": ["50%"], "elefant_foot_compensation": "0.1"},
                fil_fark={}),
    "petg": dict(surec="0.16mm High Quality @BBL A1", filament="Bambu PETG Basic @BBL A1", renk="#2B2B2BFF", tip="PETG",
                 surec_fark={"wall_loops": "4", "outer_wall_speed": ["50"], "inner_wall_speed": ["90"], "sparse_infill_density": "25%", "support_top_z_distance": "0.2", "support_bottom_z_distance": "0.2",
                             "support_threshold_angle": "35", "brim_type": "no_brim", "default_acceleration": ["3000"], "outer_wall_acceleration": ["1500"], "travel_acceleration": ["6000"], "elefant_foot_compensation": "0.12"},
                 fil_fark={}),
}


# ------------------------------------------------------------------ profil
class Profil:
    def __init__(self, root):
        self.i = {}
        for d in ("machine", "process", "filament"):
            for f in os.listdir(os.path.join(root, d)):
                if f.endswith(".json"):
                    j = json.load(open(os.path.join(root, d, f), encoding="utf-8"))
                    self.i[(d, j.get("name"))] = j

    def duz(self, d, n):
        """kalitim zincirini coz (once ata, sonra 'include' sablonlari, sonra kendisi)."""
        j = self.i[(d, n)]
        b = self.duz(d, j["inherits"]) if j.get("inherits") else {}
        for t in j.get("include", []):
            b.update({k: v for k, v in self.i[(d, t)].items() if k not in ("name", "instantiation")})
        b.update({k: v for k, v in j.items() if k != "include"})
        return b


META = {"name", "inherits", "from", "instantiation", "setting_id", "type", "include", "description", "compatible_printers", "compatible_printers_condition", "compatible_prints", "compatible_prints_condition",
        "filament_id", "print_settings_id", "filament_settings_id", "printer_settings_id", "upward_compatible_machine"}


def ayarlar(pr, mz, surum):
    m = MALZEME[mz]
    a, s, f = pr.duz("machine", YAZICI), pr.duz("process", m["surec"]), pr.duz("filament", m["filament"])
    c = {}
    for q in (a, s, f):
        c.update({k: v for k, v in q.items() if k not in META})
    c.update(m["surec_fark"])
    c.update(m["fil_fark"])
    c.update({"filament_colour": [m["renk"]], "filament_type": [m["tip"]], "filament_ids": [f.get("filament_id", "")], "filament_settings_id": [m["filament"]], "print_settings_id": m["surec"], "printer_settings_id": YAZICI,
              "curr_bed_type": "Textured PEI Plate", "inherits_group": ["", "", ""], "print_compatible_printers": [YAZICI], "upward_compatible_machine": a.get("upward_compatible_machine", []),
              "different_settings_to_system": [";".join(sorted(m["surec_fark"])), ";".join(sorted(m["fil_fark"])), ""],
              "from": "project", "name": "project_settings", "version": surum})
    return c


# ------------------------------------------------------------------ dizilim
_ag = {}


def ag(n):
    if n not in _ag:
        t = trimesh.load(os.path.join(STL, n + ".stl"))
        c = (t.bounds[0] + t.bounds[1]) / 2
        t.apply_translation([-c[0], -c[1], -t.bounds[0][2]])
        _ag[n] = t
    return _ag[n]


def donme(n):
    """gizli yon tablanin arkasina (+Y) gelsin diye z etrafinda donme (derece); yoksa None."""
    g = PARCA.get(n, {}).get("gizli")
    if g is None:
        return None
    v = CP.rot_up(UP[n]) @ g
    return (90.0 - math.degrees(math.atan2(v[1], v[0]))) % 360


def golge(n, deg, pay, px=1.0):
    """ustten gorunus maskesi (1 mm), pay kadar buyutulmus; orijin maskenin ortasi."""
    v = ag(n).vertices
    a = math.radians(deg)
    q = v[:, :2] @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    r = int(np.ceil(np.abs(q).max() + pay + 3))
    m = np.zeros((2 * r + 1, 2 * r + 1), np.uint8)
    tri = np.round((q[ag(n).faces] + r) * 16).astype(np.int32)
    for i in range(0, len(tri), 20000):
        for t in tri[i:i + 20000][:: max(1, len(tri) // 60000)]:
            cv2.fillConvexPoly(m, t, 255, lineType=cv2.LINE_8, shift=4)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    p = int(round(pay))
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * p + 1, 2 * p + 1))) if p else m


def dizil(items, ara=6.0, kenar=5.0):
    """acgozlu yerlestirme: buyukten kucuge, tabla ortasina en yakin bos yer. -> [(ad, x, y, derece)]"""
    N = int(BED) + 1
    occ = np.zeros((N, N), np.uint8)
    k = int(kenar)
    occ[:k] = occ[-k:] = 255
    occ[:, :k] = occ[:, -k:] = 255
    occ[222:, 224:] = 255                                       # kafanin sarma algilama kosesi (sag arka) bos kalir
    L = []
    for n, q in items:
        L += [n] * q
    L.sort(key=lambda n: -float(np.prod(ag(n).extents[:2])))
    yy, xx = np.mgrid[0:N, 0:N]
    out = []
    for n in L:
        o = PARCA.get(n, {})
        d0 = donme(n)
        best = None
        for d in ([d0] if d0 is not None else [0, 90]):
            b = float(o.get("brim", 0)) + (3.0 if o.get("destek") else 0.0)
            m = golge(n, d, b + ara / 2)
            r = m.shape[0] // 2
            hit = cv2.filter2D((occ > 0).astype(np.float32), -1, (m > 0).astype(np.float32), borderType=cv2.BORDER_CONSTANT, anchor=(r, r)) if m.shape[0] < 900 else None
            # filter2D sinir disini 0 sayar: maskenin tabla disina tasmasini ayrica engelle
            ys, xs = np.nonzero(m)
            ok = (hit < 0.5) & (xx + xs.min() - r >= 0) & (xx + xs.max() - r < N) & (yy + ys.min() - r >= 0) & (yy + ys.max() - r < N)
            if not ok.any():
                continue
            c = np.where(ok, np.hypot(xx - 124.0, yy - 124.0) + 0.02 * yy, 1e9)
            i = np.unravel_index(np.argmin(c), c.shape)
            if best is None or c[i] < best[0]:
                best = (float(c[i]), int(i[1]), int(i[0]), d, m, r)
        if best is None:
            raise RuntimeError(f"tablaya sigmadi: {n}")
        _, x, y, d, m, r = best
        ys, xs = np.nonzero(m)
        occ[ys + y - r, xs + x - r] = 255
        out.append((n, float(x), float(y), d))
    # hepsini ortala (kose yasagini bozmadan)
    return out


# ------------------------------------------------------------------ 3MF
def _f(v):
    return f"{v:.5g}" if abs(v) < 1e-4 else f"{v:.4f}".rstrip("0").rstrip(".")


def nesne_ayari(n):
    o = PARCA.get(n, {})
    r = {}
    if "gizli" in o:
        r["seam_position"] = "back"
    if o.get("brim"):
        r["brim_type"], r["brim_width"] = "outer_only", str(o["brim"])
    if o.get("destek"):
        r["enable_support"], r["support_type"] = "1", "tree(auto)"
        r["support_on_build_plate_only"] = "1" if o.get("tabla") else "0"
    if o.get("duvar"):
        r["wall_loops"] = str(o["duvar"])
    if o.get("yavas"):                                       # uzun, ince, dik duran parca: titremesin
        r["outer_wall_speed"], r["inner_wall_speed"], r["sparse_infill_speed"], r["internal_solid_infill_speed"] = "40", "60", "80", "80"
    if o.get("dolgu"):
        r["sparse_infill_density"] = f"{o['dolgu']}%"
        if o["dolgu"] == 100:
            r["sparse_infill_pattern"] = "zig-zag"
    return r


def yaz(ad, mz, tablalar, cfg, surum):
    """tablalar: [(isim, [(parca, x, y, derece)])]"""
    n = len(tablalar)
    s = math.sqrt(n)
    cols = round(s) + 1 if s > round(s) else round(s)
    res, items, objs, plates = [], [], [], []
    oid = 1
    ident = 100
    for p, (isim, L) in enumerate(tablalar):
        ox, oy = (p % cols) * BED * GAP, -(p // cols) * BED * GAP
        inst = []
        for k, (part, x, y, d) in enumerate(L):
            t = ag(part)
            vs = "".join(f'<vertex x="{_f(a)}" y="{_f(b)}" z="{_f(c)}"/>' for a, b, c in t.vertices)
            fs = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in t.faces)
            res.append(f'  <object id="{oid}" type="model">\n   <mesh>\n    <vertices>{vs}</vertices>\n    <triangles>{fs}</triangles>\n   </mesh>\n  </object>\n')
            res.append(f'  <object id="{oid + 1}" type="model">\n   <components>\n    <component objectid="{oid}" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>\n   </components>\n  </object>\n')
            a = math.radians(d)
            c_, s_ = math.cos(a), math.sin(a)
            tr = " ".join(_f(v) for v in (c_, s_, 0, -s_, c_, 0, 0, 0, 1, ox + x, oy + y, 0))
            items.append(f'  <item objectid="{oid + 1}" transform="{tr}" printable="1"/>\n')
            nm = part.split("/")[-1]
            m = "".join(f'    <metadata key="{q}" value="{w}"/>\n' for q, w in nesne_ayari(part).items())
            objs.append(f'  <object id="{oid + 1}">\n    <metadata key="name" value="{nm}"/>\n    <metadata key="extruder" value="1"/>\n{m}    <part id="{oid}" subtype="normal_part">\n      <metadata key="name" value="{nm}"/>\n'
                        f'      <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>\n      <mesh_stat face_count="{len(t.faces)}" edges_fixed="0" degenerate_facets="0" facets_removed="0" facets_reversed="0" backwards_edges="0"/>\n    </part>\n  </object>\n')
            inst.append(f'    <model_instance>\n      <metadata key="object_id" value="{oid + 1}"/>\n      <metadata key="instance_id" value="0"/>\n      <metadata key="identify_id" value="{ident}"/>\n    </model_instance>\n')
            oid += 2
            ident += 20
        plates.append(f'  <plate>\n    <metadata key="plater_id" value="{p + 1}"/>\n    <metadata key="plater_name" value="{isim}"/>\n    <metadata key="locked" value="false"/>\n    <metadata key="bed_type" value="Textured PEI Plate"/>\n' + "".join(inst) + "  </plate>\n")
    model = ('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" xmlns:BambuStudio="http://schemas.bambulab.com/package/2021">\n'
             f' <metadata name="Application">BambuStudio-{surum}</metadata>\n <metadata name="BambuStudio:3mfVersion">1</metadata>\n <metadata name="Title">{ad}</metadata>\n <resources>\n' + "".join(res) + " </resources>\n <build>\n" + "".join(items) + " </build>\n</model>\n")
    ct = ('<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
          ' <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n <Default Extension="png" ContentType="image/png"/>\n <Default Extension="gcode" ContentType="text/x.gcode"/>\n</Types>\n')
    rel = ('<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
           ' <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n</Relationships>\n')
    sl = f'<?xml version="1.0" encoding="UTF-8"?>\n<config>\n  <header>\n    <header_item key="X-BBL-Client-Type" value="slicer"/>\n    <header_item key="X-BBL-Client-Version" value="{surum}"/>\n  </header>\n</config>\n'
    os.makedirs(OUT, exist_ok=True)
    f = os.path.join(OUT, ad + ".3mf")
    with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("[Content_Types].xml", ct)
        z.writestr("_rels/.rels", rel)
        z.writestr("3D/3dmodel.model", model)
        z.writestr("Metadata/model_settings.config", '<?xml version="1.0" encoding="UTF-8"?>\n<config>\n' + "".join(objs) + "".join(plates) + "  <assemble>\n  </assemble>\n</config>\n")
        z.writestr("Metadata/slice_info.config", sl)
        if cfg is not None:
            z.writestr("Metadata/project_settings.config", json.dumps(dict(sorted(cfg.items())), indent=4))
    return f


def resim(ad, tablalar):
    """tabla dizilimi kontrol resmi (ustten golge)."""
    s = 3
    H = []
    for isim, L in tablalar:
        im = np.full((int(BED) * s, int(BED) * s, 3), 246, np.uint8)
        for g in range(0, 257, 32):
            cv2.line(im, (g * s, 0), (g * s, 256 * s), (225, 225, 225), 1)
            cv2.line(im, (0, g * s), (256 * s, g * s), (225, 225, 225), 1)
        cv2.rectangle(im, (226 * s, 0), (256 * s, 32 * s), (205, 205, 235), -1)
        for n, x, y, d in L:
            t = ag(n)
            a = math.radians(d)
            q = t.vertices[:, :2] @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]) + [x, y]
            z = t.vertices[:, 2]
            nz = np.abs(t.face_normals[:, 2])
            o = np.argsort(z[t.faces].mean(1))
            px = np.round(np.c_[q[:, 0] * s, (256 - q[:, 1]) * s] * 16).astype(np.int32)
            for f in o[:: max(1, len(o) // 90000)]:
                c = int(70 + 110 * nz[f])
                cv2.fillConvexPoly(im, px[t.faces[f]], (c, c, c), lineType=cv2.LINE_8, shift=4)
            cv2.putText(im, n.split("/")[-1][:18], (int(q[:, 0].min() * s), int((256 - q[:, 1].max()) * s) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 200), 1, cv2.LINE_AA)
        bar = np.full((34, im.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, isim, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 1, cv2.LINE_AA)
        H.append(np.vstack([bar, im]))
    while len(H) % 3:
        H.append(np.full_like(H[0], 255))
    im = np.vstack([np.hstack([np.pad(h, ((4, 4), (4, 4), (0, 0)), constant_values=255) for h in H[i:i + 3]]) for i in range(0, len(H), 3)])
    f = os.path.join(OUT, f"tabla_{ad}.png")
    cv2.imwrite(f, cv2.resize(im, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
    return f


if __name__ == "__main__":
    pr = Profil(sys.argv[1])
    surum = sys.argv[2] if len(sys.argv) > 2 else "02.09.02.62"
    ozet = {}
    for ad, (mz, T) in PROJE.items():
        yer = [(isim, dizil(L)) for isim, L in T]
        f = yaz(ad, mz, yer, ayarlar(pr, mz, surum), surum)
        g = resim(ad, yer)
        ozet[ad] = {"malzeme": mz, "tablalar": [{"ad": i, "parcalar": [{"dosya": n, "x": x, "y": y, "donme": round(d, 1), "ayar": nesne_ayari(n)} for n, x, y, d in L]} for i, L in yer]}
        print(ad, len(yer), "tabla", round(os.path.getsize(f) / 1e6, 1), "MB", os.path.basename(g), flush=True)
    json.dump(ozet, open(os.path.join(OUT, "tablalar.json"), "w"), indent=1, ensure_ascii=False)
