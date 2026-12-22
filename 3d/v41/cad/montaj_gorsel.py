"""Montaj kilavuzu gorselleri: patlatilmis, etiketli (beyaz zemin). Cikti: ../_work/klavuz/*.png
Kullanim: V41_FINE=0.8 python3 montaj_gorsel.py [taslak] [ad parcasi ...]"""
import math
import os
import sys
import time
import numpy as np
import cv2
import trimesh
from PIL import Image, ImageDraw, ImageFont
import p41 as P
import sdfk as S
import asm as A
import komp as K
import rear as RR
import rend as R
import mrender as MR
import kask as KK
import kablo_gorsel as KG
import cables as CB
import goruntuler as GR

OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_work", "klavuz"))
os.makedirs(OUT, exist_ok=True)
F = lambda n, s: ImageFont.truetype(f"/usr/share/fonts/opentype/inter/Inter-{n}.otf", s)
BOX = S.m_box
R.MAT["steel"] = {"type": "roughconductor", "material": "Cr", "distribution": "ggx", "alpha": 0.30, "specular_reflectance": {"type": "rgb", "value": [0.62, 0.62, 0.64]}}


def mrk(m):
    b = m.bounding_box()
    return np.array([(b[i] + b[i + 3]) / 2 for i in range(3)])


def gorunen(objs, tms, idx, eye):
    """etiketin ucu: parcanin kameradan gercekten gorunen noktalarinin ortasina en yakin olani (isin testi)."""
    import mitsuba as mi
    if "sc" not in _iz:
        _iz["sc"] = mi.load_dict({"type": "scene", **{f"o{i}": {"type": "ply", "filename": p, "bsdf": {"type": "diffuse"}} for i, (p, _) in enumerate(objs)}})
    out = []
    for i in idx:
        q, f = trimesh.sample.sample_surface(tms[i], 1600, seed=3)
        q, n = np.array(q), np.array(tms[i].face_normals[f])
        v = q - eye
        L = np.linalg.norm(v, axis=1)
        ok = np.sum(v * n, 1) < 0
        r = mi.Ray3f(mi.Point3f(*[float(x) for x in eye]), mi.Vector3f(np.array((np.asarray(v) / np.asarray(L)[:, None]).T, dtype=np.float32, order="C")))
        t = np.array(_iz["sc"].ray_intersect(r).t)
        ok &= np.abs(t - L) < 0.25
        out.append(q[ok])
    q = np.vstack(out) if out else np.zeros((0, 3))
    if len(q) < 4:
        return None
    c = np.median(q, axis=0)
    return q[int(np.argmin(np.linalg.norm(q - c, axis=1)))]


_iz = {}


def ciz(ad, sahne, yon, etiket, size=(1500, 1000), spp=72, up=(0, 0, 1), fov=22, yan=330, margin=0.93, target=None, dist=None, ustalt=0, yazi=1.4):
    """sahne: [(kati, malzeme, ad)]; etiket: [(parca adi | nokta, 'numara', 'metin', yan|None)]"""
    yan, ustalt = int(yan * yazi), int(ustalt * yazi)
    objs, tms = [], []
    for k, (m, mat, *_) in enumerate(sahne):
        t = R.tri(m)
        tms.append(t)
        try:
            ms = trimesh.graph.smooth_shade(t, angle=np.radians(30)) if mat != "glass" else t
        except Exception:
            ms = t
        objs.append((MR.ply_of(ms, f"mk_{ad}_{k}"), R.MAT[mat]))
    t0, L = R.fit(tms, yon, up, fov, size, margin, target)
    L = dist or L
    d = np.asarray(yon, float) / np.linalg.norm(yon)
    eye = t0 + d * L
    _iz.clear()
    uc = {}
    for key, *_ in etiket:
        if isinstance(key, str):
            q = gorunen(objs, tms, [i for i, o in enumerate(sahne) if o[2] == key], eye)
            uc[key] = q if q is not None else mrk(next(o[0] for o in sahne if o[2] == key))
            if q is None:
                print("   gorunmuyor:", ad, key)
    ham = os.path.join(OUT, f"ham_{ad}.png")
    if os.environ.get("V41_HAM") and os.path.exists(ham):                    # yalniz etiketleri yeniden ciz
        im = Image.open(ham).convert("RGB")
    else:
        im = MR.render(objs, eye, t0, fov=fov, size=size, spp=spp, up=up, bg_top=(255, 255, 255), bg_bot=(255, 255, 255), env=0.55)
        im.save(ham)
    for o, _ in objs:
        try:
            os.remove(o)
        except OSError:
            pass
    a = cv2.fastNlMeansDenoisingColored(np.array(im)[:, :, ::-1], None, 2.4, 2.4, 5, 15)[:, :, ::-1]
    W, H = size
    tuv = Image.new("RGB", (W + 2 * yan, H + 2 * ustalt), "white")
    tuv.paste(Image.fromarray(a.astype(np.uint8)), (yan, ustalt))
    dr = ImageDraw.Draw(tuv)
    r = np.cross(np.asarray(up, float), d)
    r /= np.linalg.norm(r)
    u = np.cross(d, r)
    f = (W / 2) / math.tan(math.radians(fov / 2))
    L_, R_, U_, D_ = [], [], [], []
    for key, no, txt, yn in etiket:
        q = uc[key] if isinstance(key, str) else np.asarray(key, float)
        v = q - eye
        z = -float(v @ d)
        px, py = yan + W / 2 + float(v @ r) / z * f, H / 2 - float(v @ u) / z * f
        py += ustalt
        if yn in ("ust", "alt"):
            (U_ if yn == "ust" else D_).append([px, py, no, txt])
        else:
            (L_ if (yn == "sol" or (yn is None and px < yan + W / 2)) else R_).append([py, px, no, txt])
    k = max(1.0, size[0] / 1500) * yazi
    fb, ft = F("SemiBold", int(27 * k)), F("Regular", int(24 * k))
    for lst, sol in ((L_, True), (R_, False)):
        lst.sort()
        n = len(lst)
        if not n:
            continue
        hs = [int(((34 if e[2] else 2) + 29 * (1 + e[3].count("\n"))) * k) for e in lst]
        y = [e[0] - h / 2 for e, h in zip(lst, hs)]
        for _ in range(400):                                    # ust uste binmesin
            for i in range(n - 1):
                o = y[i] + hs[i] + 14 * k - y[i + 1]
                if o > 0:
                    y[i] -= o / 2
                    y[i + 1] += o / 2
            y[0] = max(y[0], 12)
            y[-1] = min(y[-1], H - hs[-1] - 12)
        for e, yy, h in zip(lst, y, hs):
            py, px, no, txt = e
            w = max([dr.textlength(q, font=ft) for q in txt.split("\n")] + [dr.textlength(no, font=fb)])
            x = 18 * k if sol else W + 2 * yan - 18 * k - w
            dr.text((x, yy), no, font=fb, fill=(20, 20, 20))
            dr.multiline_text((x, yy + (32 * k if no else 0)), txt, font=ft, fill=(80, 80, 84), spacing=5)
            x1 = x + w + 12 * k if sol else x - 12 * k
            ym = yy + 17 * k
            xm = min(x1 + 60 * k, px) if sol else max(x1 - 60 * k, px)
            dr.line([(x1, ym), (xm, ym), (px, py)], fill=(200, 84, 20), width=max(2, int(2.4 * k)), joint="curve")
            q = 6 * k
            dr.ellipse([px - q, py - q, px + q, py + q], fill=(200, 84, 20))
    for lst, ust in ((U_, True), (D_, False)):                   # yatay acilmis sahnelerde etiketler ustte / altta
        lst.sort()
        n = len(lst)
        if not n:
            continue
        ws = [max([dr.textlength(q, font=ft) for q in e[3].split("\n")] + [dr.textlength(e[2], font=fb)]) for e in lst]
        x = [e[0] - w / 2 for e, w in zip(lst, ws)]
        for _ in range(600):
            for i in range(n - 1):
                o = x[i] + ws[i] + 34 * k - x[i + 1]
                if o > 0:
                    x[i] -= o / 2
                    x[i + 1] += o / 2
            x[0] = max(x[0], 14)
            x[-1] = min(x[-1], W + 2 * yan - ws[-1] - 14)
        for e, xx, w in zip(lst, x, ws):
            px, py, no, txt = e
            h = int(((34 if no else 2) + 29 * (1 + txt.count("\n"))) * k)
            yy = 14 if ust else H + 2 * ustalt - 14 - h
            if no:
                dr.text((xx + (w - dr.textlength(no, font=fb)) / 2, yy), no, font=fb, fill=(20, 20, 20))
            for j, q_ in enumerate(txt.split("\n")):
                dr.text((xx + (w - dr.textlength(q_, font=ft)) / 2, yy + ((33 if no else 0) + 29 * j) * k), q_, font=ft, fill=(80, 80, 84))
            xm = xx + w / 2
            y1 = yy + h + 8 * k if ust else yy - 8 * k
            ym = y1 + 34 * k if ust else y1 - 34 * k
            dr.line([(xm, y1), (xm, ym), (px, py)], fill=(200, 84, 20), width=max(2, int(2.4 * k)), joint="curve")
            q = 6 * k
            dr.ellipse([px - q, py - q, px + q, py + q], fill=(200, 84, 20))
    p = os.path.join(OUT, ad + ".png")
    tuv.save(p)
    return p


T = lambda m, *v: m.translate(list(v))


def tup():
    sc = GR.patlat()
    e = [("goz_lastigi", "T07", "göz lastiği\nTPU", "ust"), ("tup_kapak", "T09", "kapak\nen son", "ust"), ("kovan", "T01", "kovan", "alt"), ("ara_halka", "T06", "ara halka\nönce 1.5 mm", "ust"), ("goz_mercegi", "", "göz\nmerceği", "ust"), ("mercek_halka", "T05", "mercek\nhalkası", "alt"),
         ("M2.5x16_yigin0", "4 × M2.5 × 16", "taşıyıcı + kamera\n→ T02", "ust"), ("ekran", "", "ekran", "alt"), ("tasiyici", "T04", "taşıyıcı", "alt"), ("M2x4_ekran1", "4 × M2 × 4", "ekran\n→ taşıyıcı", "ust"), ("kamera", "", "HQ kamera\nsoket üstte", "alt"),
         ("orta", "T02", "orta gövde", "ust"), ("siperlik", "T03", "siperlik\nit, 24° çevir", "alt"), ("on_lastik", "T08", "ön halka\nTPU", "ust"), ("M3x6h_cene0", "2 × M3 × 6 havşa", "alttan", "alt")]
    return sc, (0.32, -1, 0.42), e, dict(size=(2300, 760), yan=60, ustalt=170, yazi=1.0)


def kopru():
    p = lambda k: A.part(k)[0]
    sc = [(p("kopru_govde"), "metal", "govde")]
    for s in (1, -1):
        hw, scr = K.hinge_hw(s)
        for k, m, _ in hw:
            v = (0, 0, 30) if "somun" in k else (46, 0, 0) if "konik" in k else None
            if v:
                sc.append((T(m, *v), "steel", k))
            elif s > 0:
                sc.append((T(m, 0, 19, -43), "steel", k))
        for k, (h, b), *_ in scr:
            sc.append((T(h + b, 62, 0, 0), "steel", k))
    for k in ("orta", "kovan", "siperlik", "goz_lastigi", "on_lastik"):
        sc.append((T(A.place_tube(p(k), 1, 64.0), 0, 19, -43), A.part(k)[1], "tup_" + k))
    bp = {k: m for k, m, _ in K.bridge_parts()}
    sc += [(T(p("ir_tutucu"), 26, 0, 0), "metal", "takoz"), (T(bp["ir_yildiz"], 36, 0, 0), "steel", "yildiz"), (T(bp["tir_lens"], 52, 0, 0), "cam_acik", "tir")]
    sc += [(T(p("kopru_kapak"), 0, 0, 66), "metal", "kapak"), (T(bp["enkoder"], 0, 0, 40), "steel", "enkoder"), (T(bp["enkoder_somunu"], 0, 0, 88), "steel", "esomun"), (T(p("tac"), 0, 0, 104), "metal", "tac")]
    for k, (h, b), *_ in K.bridge_screws():
        sc.append((T(h + b, 34, 0, 66), "steel", k))
    sc.append((T(p("yuz_maske"), 86, 0, 0), "tpu", "maske"))
    e = [("govde", "B01", "köprü gövdesi", "sol"), ("M5_somun_1", "2 × M5 somun", "cebe üstten bırak,\nöne sür", None), ("M5x30_mentese_1", "2 × M5 × 30", "önden, konik pulla", None), ("tup_orta", "tüp", "iki düz pulla,\nalttan–dıştan", None),
         ("takoz", "B05", "IR takozu", None), ("yildiz", "", "IR yıldız LED", None), ("tir", "", "TIR lens", None), ("kapak", "B02", "köprü kapağı", None), ("enkoder", "", "EC11, alttan", None), ("tac", "B04", "taç", None),
         ("M2.5x8_kopru_1", "2 × M2.5 × 8", "önden", None), ("maske", "B03", "yüz maskesi, TPU,\nen son", None)]
    return sc, (1, 0.78, 0.42), e, dict(size=(1400, 1180), yan=330)


def catal():
    p = lambda k: A.part(k)[0]
    sc = [(p("cekirdek"), "metal", "cekirdek"), (p("catal"), "metal", "catal"), (p("kopru_govde"), "metal_dark", "govde")]
    hw, scr = K.fork_hw()
    for k, m, _ in hw:
        s = 1 if k.endswith("_1") else -1
        if k.startswith("M3x12"):                                             # alttan girer: kendi ekseni boyunca asagi acilir
            sc.append((T(m, -30 * P.STOP_U[0], 0, -30 * P.STOP_U[1]), "steel", k))
            continue
        dy = {"M5_genis_dis": 16, "M5_konik_ust": 27, "M5_somun_ust": 40, "M4_konik": 17}.get(k.rsplit("_", 1)[0], 0)
        sc.append((T(m, 0, s * dy, 0), "steel", k))
    for k, (h, b), *_ in scr:
        s = 1 if k.endswith("_1") else -1
        sc.append((T(h + b, 0, s * (28 if k.startswith("M4") else 0), 0), "steel", k))
    sc += [(T(p("topuz_sol"), 0, 60, 0), "metal", "topuz_sol"), (T(p("topuz"), 0, -60, 0), "metal", "topuz"), (T(p("catal_kapak"), 26, 0, 40), "tpu", "lid")]
    e = [("cekirdek", "C03", "çekirdek", None), ("catal", "C01", "çatal", "sol"), ("topuz_sol", "C05 (sol)", "içinde FİBERLİ M5 somun\nbir kere ayarla", None), ("topuz", "C05 (sağ)", "içinde düz M5 somun\ngevşet – kaldır – sık", None),
         ("M5_genis_dis_1", "geniş pul + konik pul", "pilonla topuzun arası", None), ("M4x12_catal_1", "M4 × 12 + konik pul", "eğim mafsalı, iki yan", None), ("lid", "C02", "çatal kapağı, TPU", None), ("M3x12_dayama_1", "2 × M3 × 12 setskur", "indirme dayaması,\niki kolda, alttan", None), ("M4_somun_-1", "2 × M4 somun", "kulağın iç yüzünden", "sol")]
    return sc, (1, 0.55, 0.62), e, dict(size=(1500, 1000), yan=330)


def bantlar():
    sc = GR.yuvalar()
    sc.append(((A.part("bant_ic_kapak")[0] ^ BOX(-120, 40, -78, 78, -40, 130)).translate([-34, 22, 0]), "tpu", "ic_kapak"))
    e = [("cekirdek", "C03", "çekirdek, kafa tarafı", None), ("ped", "C04", "alın pedi: en son,\nT uçlarını kilitler", None), ("bant", "C07", "kablo bandı", None), ("kanat", "C09", "yan kanat", None), ("ust", "C10", "tepe bağlantısı", None), ("ic_kapak", "C08", "bandın iç kapağı:\nkablolar yattıktan sonra", None), ("kanca", "K04", "kask ön kancası\n(yalnız kaskta)", None), ("yuva_tapa", "C11", "yuva tapası: kancanın\nyerine, kafada", None)]
    return sc, (-1, 0.45, 0.35), e, dict(size=(1400, 1050), yan=330)


def kablo_ust():
    ort = ("kopru_kapak", "tac", "catal_kapak", "tup_kapak_L", "tup_kapak_R", "yuz_maske", "nokta", "ir_cam")
    sc = [o for o in GR.on() if o[2] not in ort] + GR.kablolar()
    e = [((36.5, 32.0, 21.5), "1. kat", "tüpün tepsisinde", None), ((36.5, 2.0, 35.5), "2. kat", "köprünün ortasında,\nsağ şerit sol şeridin üstüne", "sag")]
    return sc, (0.35, 0.62, 1), e, dict(size=(1400, 1000), yan=370, target=(20, 4, 40), dist=520)


def kablo_kafa():
    near = BOX(-78, 200, -80, 80, -60, 140)
    kes = [((m ^ near) if k in ("kablo_bandi", "bant_ic_kapak", "sag_kanat") or a in ("ffc", "wire") else m, a, k) for m, a, k in [o for o in GR.on() if o[2] not in ("ped", "bant_ic_kapak")] + GR.kablolar()]
    sc = [o for o in kes if not (hasattr(o[0], "is_empty") and o[0].is_empty())]
    e = [((-20, 0, 49.0), "3. kat", "çekirdeğin içinde,\nüstten gelir, sola döner", "sag"), ((-19, 0, 63.0), "C02'nin dili", "kabloyla birlikte açık çentikten\niner; delik yok", None), ((-30, 56, 50), "oluk", "teller dışta,\nşeritler kafa tarafında", None)]
    return sc, (-1, -0.30, 0.34), e, dict(size=(1400, 1000), yan=410, target=(-20, 8, 52), dist=420)


def arka():
    p = lambda k: A.part(k)[0]
    rp = {k: (m, a) for k, m, a in K.rear_parts()}
    Z = lambda m, z, y=0: T(m, 0, y, z)
    sc = [(p("arka_taban"), "metal_dark", "taban"), (Z(rp["hucre"][0], 30), "batt", "hucre"), (Z(p("batarya_kapagi"), 56), "metal_dark", "kapak")]
    sc += [(Z(rp[b[0]][0], 74), "board", b[0]) for b in K.BOARDS] + [(Z(rp["sarj_karti"][0], 74), "board", "sarj")]
    sc += [(Z(rp[k][0], 40), rp[k][1] if rp[k][1] in R.MAT else "steel", k) for k in ("pi5", "sogutucu", "gpio_yuva")]
    sc += [(Z(p("arka_kabuk"), 122), "metal", "kabuk"), (Z(rp["anahtar"][0], 122), "steel", "anahtar"), (Z(p("usb_tapa"), 122, -16), "tpu", "tapa")]
    for k, (h, b), *_ in K.rear_screws():
        z = -62 if k.startswith("M3x8h") else 76 if "pi" in k else 92 if "kapak" in k else 122
        sc.append((Z(h + b, z, -12 if "anahtar" in k else 0), "steel", k))
    sc += [(Z(p(f"yastik_{a}_{b}"), -34), "tpu", f"yastik_{a}_{b}") for a in ("sol", "sag") for b in ("ust", "alt")]
    e = [("taban", "R02", "iç şasi", None), ("hucre", "", "LiPo 11 × 60 × 100\naltına 0.5–1 mm köpük", None), ("kapak", "R03", "batarya kapağı\n2 × M2.5 × 6", None), ("boost", "", "kartlar\nköpük bantla", None), ("pi5", "", "Pi 5\n4 × M2.5 × 5", None),
         ("kabuk", "R01", "arka kabuk", None), ("M3x8h_kabuk0", "4 × M3 × 8 havşa", "yastıklardan önce", None), ("yastik_sol_ust", "R04a–d", "yastıklar, TPU", None), ("M2x5h_anahtar1", "", "güç sürgüsü\n2 × M2 × 5 + somun", "sag")]
    return sc, (-0.95, 0.5, 0.42), e, dict(size=(1700, 900), yan=300, up=(0, 1, 0))


def arka_acik():
    sc, yon, e, kw = None, None, None, None
    sc = GR.arka(False) + [o for o in GR.on() if o[2] in ("kablo_bandi", "sag_kanat")] + [o for o in GR.kablolar() if o[2] in ("ffc_L_5", "ffc_L_6", "ffc_L_7", "ffc_R_5", "ffc_R_6", "ffc_R_7", "tel_5", "tel_6", "tel_7")]
    C, W = GR.C, GR.W
    wf = CB.wf_in(1) + CB.KT
    uf = P.PI_U0 + 56 - 8.5
    B_ = lambda v: tuple(CB.bay_pt(uf, v, wf + 0.2))
    e = [(B_(-19.0), "4. kat", "Ethernet jakının üstünde,\nyukarı döner", None), (B_(10.0), "S ilmek", "şeridin fazlası burada", None),
         ("boost", "boost", "5.1 V / 5 A", "sag"), ("bms", "BMS", "≥ 10 A", "sag"), ("yuk_anahtari", "yük anahtarı", "Pololu 2810", "sag"), ("ir_surucu", "IR sürücü", "AO3400 + 22 Ω", "sag"), ("sarj_karti", "şarj kartı", "USB-C", "sag"), ("anahtar", "güç sürgüsü", "altta", None)]
    return sc, tuple(W(-0.15, 0.35, 1)), e, dict(size=(1400, 1050), yan=300, target=tuple(C(0, 0, 4)), dist=470)


def kapak():
    sc = GR.siyah(GR.on()) + [o for o in GR.ilmekler() if not o[2].endswith(("_4", "_5", "_6", "_7", "_8"))]
    return sc, (1, 0.62, 0.36), [], dict(size=(2300, 1150), yan=0, margin=0.97, yazi=1.0)


def kaskta():
    sc = GR.kaskta()
    e = [("kanca", "K04", "ön kanca: ağız ve\niniş kaskına göre", "sol"), ("catal", "K02", "uzun çatal", "sol"), ("kapak", "K03", "çatalın kapağı, TPU", "sol"), ("cekirdek", "C03", "aynı plaka", "sol"),
         ("bant", "C07", "kablo bandı tepeden", None), ("arka_kabuk", "R01", "arka modül", "sag"), ("arka_kanca", "K05", "arka kanca,\nlastikle gerilir", "sag"), ("sol_kanat", "C09", "boş yanlara kanat\nya da C11 tapa", "sag")]
    return sc, (0.10, 1, 0.10), e, dict(size=(1750, 1060), yan=300, yazi=1.35)


def ayar():
    sc, _, _, _ = kapak()
    e = [("tac", "Taç", "çevir: parlaklık\nbas: gece / dron\nuzun bas: IR", "sol"), ("yuz_maske", "Göz aralığı", "tüpleri elle çevir;\nsıkılığı maskenin altındaki\niki M5 × 30'da", "sol"),
         ("topuz", "Sağ topuz", "gevşet, kaldır, sık", "sol"), ("topuz_sol", "Sol topuz", "bir kere ayarla", "sag"), ("tapa_1", "Eğim", "C06 tapasının altındaki\nM4 × 12, iki yanda", "sag"), ("goz_lastigi_L", "Yükseklik", "topuzlar gevşekken;\nsonra iki setskur", "sag")]
    return sc, (1, 0.62, 0.36), e, dict(size=(1500, 860), yan=330, margin=0.97)


SAHNE = {"m10_ayar": ayar, "m0_kapak": kapak, "m9_kask": kaskta, "m1_tup": tup, "m2_kopru": kopru, "m3_catal": catal, "m4_kablo_ust": kablo_ust, "m5_kablo_kafa": kablo_kafa, "m6_bantlar": bantlar, "m7_arka": arka, "m8_arka_acik": arka_acik}


def main(a):
    tas = "taslak" in a
    pat = [x for x in a if x != "taslak"]
    t = time.time()
    for n, f in SAHNE.items():
        if pat and not any(x in n for x in pat):
            continue
        sc, yon, e, kw = f()
        sc = [o for o in sc if not (hasattr(o[0], "is_empty") and o[0].is_empty())]
        ciz(n, sc, yon, e, spp=24 if tas else 96, **kw)
        print(n, round(time.time() - t), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
