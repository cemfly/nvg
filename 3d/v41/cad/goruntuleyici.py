"""3B goruntuleyici verisi: butun parcalar sadelestirilir, sikistirilir ve tek HTML dosyasina gomulur (internet gerekmez).
Kullanim: python3 goruntuleyici.py  -> ../NVG41_3B_goruntuleyici.html"""
import base64
import gzip
import json
import math
import os
import sys
import numpy as np
import trimesh
import p41 as P
import sdfk as S
import asm as A
import komp as K
import mount as M
import rear as RR
import bant as BN
import kask as KK
import cables as CB
import kablo_gorsel as KG
import gorsel as G
import ilmek as I
import mrender as MR

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
W = os.path.join(ROOT, "_work", "viewer")

AD = {  # parca: (no, Turkce ad, malzeme, not)
    "goz_lastigi": ("T07", "göz lastiği", "TPU", "göz tarafındaki son halka, kare tırtık"),
    "kovan": ("T01", "kovan", "PLA Metal", "göz merceği ve ekran burada; sağ ve sol ayrı dosya"),
    "ara_halka": ("T06", "ara halka", "PLA Metal", "netlik ayarı: 0,5 / 1 / 1,5 / 2 mm'den biri takılır"),
    "mercek_halka": ("T05", "mercek halkası", "PLA Metal", "göz merceğini önden bastırır"),
    "tasiyici": ("T04", "ekran taşıyıcı", "PLA Metal", "ekran buna 4 adet M2×4 ile bağlanır"),
    "orta": ("T02", "orta gövde", "PLA Metal", "kamera ve menteşe göbeği; sağ ve sol ayrı dosya"),
    "siperlik": ("T03", "siperlik", "PLA Metal", "itilir, 24° çevrilince kilitlenir"),
    "on_lastik": ("T08", "ön lastik", "TPU", "tüpün en ucundaki halka, kare tırtık"),
    "tup_kapak": ("T09", "tüp kapağı", "PLA Metal", "kablo bunun altından köprüye çıkar"),
    "kopru_govde": ("B01", "köprü gövdesi", "PLA Metal", "menteşeler, kablo yatağı, IR yuvası"),
    "kopru_kapak": ("B02", "köprü kapağı", "PLA Metal", "arkası kancalı, önü 2 vida"),
    "yuz_maske": ("B03", "yüz maskesi", "TPU", "vidaları gizler, IR merceğini tutar"),
    "tac": ("B04", "taç", "PLA Metal", "çevir: parlaklık · bas: gece/drone · uzun bas: IR"),
    "ir_tutucu": ("B05", "IR takozu", "PETG / PLA Metal", "IR LED'i merceğe bastırır; LED ısındığı için PETG daha iyi"),
    "kor_gobek": ("B06", "kör göbek", "PLA Metal", "Faz 1: boş menteşeyi doldurur"),
    "pencere_tapa": ("B07", "pencere tapası", "TPU", "Faz 1: boş kablo penceresini kapatır"),
    "catal": ("C01", "çatal", "PLA Metal", "tek parça U; her göz tüpünün üstünde bir kol"),
    "catal_kapak": ("C02", "çatal kapağı", "TPU", "arka dili kablo ilmeğini, ön dudağı köprüyle arasını örter"),
    "cekirdek": ("C03", "evrensel çekirdek", "PLA Metal", "dört yanında aynı yuva; kafada ve kaskta aynı parça"),
    "ped": ("C04", "alın pedi", "TPU", "çekirdeğe tık diye oturur, kabloyu kapatır"),
    "topuz": ("C05", "sağ topuz", "PLA Metal", "gevşet, kaldır, sık (düz somun)"),
    "topuz_sol": ("C05", "sol topuz", "PLA Metal", "sürtünme ayarı, bir kez (fiberli somun)"),
    "tapa": ("C06", "vida tapası", "TPU", "alt mafsal vidasını örter"),
    "kablo_bandi": ("C07", "kablo bandı", "TPU", "kayış ve kablo kanalı tek parça"),
    "bant_ic_kapak": ("C08", "bant iç kapağı", "TPU", "kabloyu bandın içine kapatır"),
    "sag_kanat": ("C09", "yan kanat", "TPU", "30 mm lastik kayış buraya bağlanır"),
    "ust_baglanti": ("C10", "tepe bağlantısı", "TPU", "25 mm tepe kayışı buraya bağlanır"),
    "yuva_tapa": ("C11", "yuva tapası", "TPU", "boş kalan yuvayı kapatır: kafada alt yuva, kaskta yan kayış yoksa iki yan yuva"),
    "arka_kabuk": ("R01", "arka kabuk", "PLA Metal", "sağı kancalı, 4 vida kafa tarafından"),
    "arka_taban": ("R02", "iç şasi", "PETG / PLA Metal", "Pi 5 ve batarya yan yana buna bağlanır"),
    "batarya_kapagi": ("R03", "batarya kapağı", "PETG / PLA Metal", "kartlar bunun üstüne çift taraflı köpük bantla"),
    "yastik_sol_ust": ("R04a", "yastık sol üst", "TPU", ""), "yastik_sol_alt": ("R04b", "yastık sol alt", "TPU", ""),
    "yastik_sag_ust": ("R04c", "yastık sağ üst", "TPU", ""), "yastik_sag_alt": ("R04d", "yastık sağ alt", "TPU", ""),
    "usb_tapa": ("R05", "USB tapası", "TPU", "şarj ağzını kapatır"),
    "kask_ped": ("K01", "kask pedi", "TPU", "kaskın yuvarlağına uyar"), "kask_catal": ("K02A", "uzun çatal", "PLA Metal", "kaskta çekirdek yukarıda durduğu için uzun; yüksek kenarlı kask için K02B var"),
    "kask_catal_kapak": ("K03A", "uzun çatal kapağı", "TPU", ""), "kanca_on": ("K04", "ön kanca", "PLA Metal", "kaskın ön kenarını tutar; üç ağız (9 / 19 / 31 mm), üç yükseklik"),
    "kanca_arka": ("K05", "arka kanca", "PLA Metal", "kaskın arka kenarını tutar; 9 / 19 / 31 mm ağız"),
    "kamera": ("", "Raspberry Pi HQ kamera", "satın alınan", "arkadan girer; kare kart 38 mm"), "lens": ("", "lens", "satın alınan", "Ø30 varsayıldı, kumpasla teyit et"),
    "ekran": ("", "1,28\" yuvarlak ekran", "satın alınan", "Waveshare GC9A01"), "ekran_fisi": ("", "ekran fişi", "satın alınan", ""), "goz_mercegi": ("", "göz merceği Ø34", "satın alınan", "v3'ün merceği; ikinci tüp için bir tane daha gerek"),
    "enkoder": ("", "EC11 döner düğme", "satın alınan", "15 mm D mil, basmalı"), "enkoder_somunu": ("", "EC11 somunu", "satın alınan", ""), "tir_lens": ("", "IR merceği (TIR) Ø20", "satın alınan", ""), "ir_yildiz": ("", "IR LED yıldız kart", "satın alınan", ""),
    "pi5": ("", "Raspberry Pi 5", "satın alınan", ""), "sogutucu": ("", "Pi 5 aktif soğutucu", "satın alınan", ""), "hucre": ("", "tek hücre LiPo, en çok 60×100×11,5", "satın alınan", "en az 6 A, tercihen 10 A verebilen koruma kartı şart"),
    "gpio_yuva": ("", "GPIO fişi", "satın alınan", ""), "gpio_teller": ("", "GPIO telleri", "satın alınan", ""), "boost": ("", "5 V yükseltici", "satın alınan", ""), "bms": ("", "1S BMS", "satın alınan", ""),
    "yuk_anahtari": ("", "yük anahtarı", "satın alınan", ""), "ir_surucu": ("", "IR sürücü", "satın alınan", ""), "sarj_karti": ("", "USB-C şarj kartı", "satın alınan", ""), "anahtar": ("", "güç sürgüsü", "satın alınan", "ana güç; yanlışlıkla kapanmasın diye gömük"),
}


def vida_ad(k):
    t = {"M2.5x16": "M2,5×16 · kamera ve ekran yığını", "M2x4": "M2×4 · ekran", "M3x6h": "M3×6 havşa · çene", "M5x30": "M5×30 · tüp menteşesi", "M2.5x8": "M2,5×8 · köprü kapağı", "M4x12": "M4×12 · alt mafsal", "M5x20": "M5×20 altı köşe · üst mafsal",
         "M3x12": "M3×12 setskur · indirme dayaması (iki kolda)", "M3x8h": "M3×8 havşa · arka kabuk", "M2.5x5": "M2,5×5 · Pi", "M2.5x6": "M2,5×6 · batarya kapağı", "M2x5h": "M2×5 havşa · güç sürgüsü", "ins_M3": "M3 pirinç insert", "ins_M25": "M2,5 pirinç insert",
         "M5_somun_ust": "M5 somun · topuz içinde", "M5_somun": "M5 somun · menteşe", "M5_puli": "M5 pul", "M5_konik": "M5 konik yaylı pul (DIN 6796)", "M5_genis": "M5 geniş pul (DIN 9021)", "M4_genis": "M4 geniş pul (DIN 9021)", "M4_konik": "M4 konik yaylı pul", "M4_somun": "M4 somun"}
    for a, b in t.items():
        if k.startswith(a):
            return b
    return k


class Veri:
    def __init__(self):
        self.ag, self.ins, self.blob, self.n = [], [], [], 0
        self.tri = 0

    def mesh(self, m, tol=0.045, angle=32):
        """-> ag no. Konum int16, normal int8; indeksler fark + zigzag."""
        t = m if isinstance(m, trimesh.Trimesh) else S.to_t(m.simplify(tol) if tol else m)
        t = trimesh.Trimesh(t.vertices, t.faces, process=False)
        try:
            t = trimesh.graph.smooth_shade(t, angle=math.radians(angle))
        except Exception:
            pass
        nrm = MR.area_normals(t)
        v, f = np.asarray(t.vertices, float), np.asarray(t.faces, np.int64)
        # kose sirasini yuz sirasina gore yeniden diz (sikistirma icin)
        o, first = np.unique(f.ravel(), return_index=True)
        o = o[np.argsort(first)]
        new = np.empty(len(v), np.int64)
        new[o] = np.arange(len(o))
        v, nrm, f = v[o], nrm[o], new[f]
        lo, hi = v.min(0), v.max(0)
        sc = float(max((hi - lo).max(), 1e-3)) / 65000.0
        q = np.round((v - lo) / sc).astype(np.int64)
        dq = np.diff(np.vstack([np.zeros((1, 3), np.int64), q]), axis=0)
        zz = lambda a: np.where(a >= 0, a * 2, -a * 2 - 1).astype(np.uint32)
        a = zz(dq).T.ravel()                                        # x'ler, y'ler, z'ler ayri: daha iyi sikisir
        b = np.clip(np.round(nrm * 127), -127, 127).astype(np.int8).T.ravel()
        c = zz(np.diff(np.r_[0, f.ravel()]))
        raw = varint(a) + b.tobytes() + varint(c)
        self.ag.append([self.n, len(raw), len(v), len(f), [round(float(x), 4) for x in lo], sc])
        self.blob.append(raw)
        self.n += len(raw)
        self.tri += len(f)
        return len(self.ag) - 1

    def ekle(self, ag, grup, mat, no, ad, malz, not_="", patla=(0, 0, 0), katman="govde", T=None, kip="", **kw):
        d = {"a": ag, "g": grup, "m": mat, "no": no, "ad": ad, "mz": malz, "p": [float(x) for x in patla], "k": katman}
        if not_:
            d["n"] = not_
        if T is not None:
            d["T"] = [round(float(x), 5) for x in np.asarray(T, float)[:3].ravel()]
        if kip:
            d["kip"] = kip
        d.update(kw)
        self.ins.append(d)


def varint(a):
    a = np.asarray(a, np.uint32)
    o = np.zeros((len(a), 5), np.uint8)
    use = np.zeros((len(a), 5), bool)
    v = a.copy()
    for i in range(5):
        use[:, i] = (i == 0) | (v > 0)
        o[:, i] = v & 0x7F
        v = v >> 7
    last = use.sum(1) - 1
    for i in range(5):
        o[(i < last), i] |= 0x80
    return o[use].tobytes()


def bilgi(k):
    return AD.get(k, ("", k, "", ""))


def main():
    D = Veri()
    dep = {}                                                          # disk STL gramlari
    try:
        for r in json.load(open(os.path.join(ROOT, "stl", "liste.json"))):
            dep[os.path.basename(r["dosya"]).split("_")[0]] = r["gram"]
    except OSError:
        pass

    def par(k, m, grup, mat, patla, katman="govde", **kw):
        no, ad, mz, nt = bilgi(k)
        D.ekle(D.mesh(m), grup, mat, no, ad, mz, nt, patla, katman, gr=dep.get(no, 0), **kw)
        return len(D.ins) - 1
    # ---------------- tup (yerel sol; sag ayna)
    px = {"goz_lastigi": -178, "kovan": -138, "ara_halka": -104, "mercek_halka": -88, "tasiyici": -44, "orta": 0, "siperlik": 26, "on_lastik": 44}
    for k in A.TUBE:
        m, mat = A.part(k)
        a = D.mesh(m)
        no, ad, mz, nt = bilgi(k)
        pt = (0, 0, 26) if k == "tup_kapak" else (px[k], 0, 0)
        kat = "govde" if k not in ("ara_halka", "mercek_halka", "tasiyici") else "ic"
        for s in ("L", "R"):
            D.ekle(a, "tup" + s, mat, no, ad, mz, nt, pt, "kapak" if k == "tup_kapak" else kat, gr=dep.get(no, 0))
    tp = {"kamera": -22, "lens": -22, "ekran": -58, "ekran_fisi": -58, "goz_mercegi": -96}
    for k, m, mat in K.tube_parts():
        t = K._c["lcd_mesh"] if False else m
        a = D.mesh(t)
        no, ad, mz, nt = bilgi(k)
        for s in ("L", "R"):
            D.ekle(a, "tup" + s, "cam" if mat == "glass" else mat, no, ad, mz, nt, (tp[k], 0, 0), "ic")
    for k, (h, b), *_ in K.tube_screws():
        a = D.mesh(h + b, 0.02)
        pt = (-74, 0, 0) if k.startswith("M2.5") else (-34, 0, 0) if k.startswith("M2x") else (0, 0, -24)
        for s in ("L", "R"):
            D.ekle(a, "tup" + s, "steel", "", vida_ad(k), "vida", "", pt, "vida")
    for k, m, _ in K.tube_inserts():
        a = D.mesh(m, 0.02)
        for s in ("L", "R"):
            D.ekle(a, "tup" + s, "brass", "", vida_ad(k), "vida", "lehim havyasıyla basılır", (0, 0, -8), "vida")
    # ---------------- kopru
    kz = 46
    par("kopru_govde", A.part("kopru_govde")[0], "kopru", "metal", (0, 0, kz))
    par("kopru_kapak", A.part("kopru_kapak")[0], "kopru", "metal", (0, 0, kz + 34), "kapak")
    par("yuz_maske", A.part("yuz_maske")[0], "kopru", "tpu", (46, 0, kz))
    par("tac", A.part("tac")[0], "kopru", "metal_dark", (0, 0, kz + 62), "kapak")
    par("ir_tutucu", A.part("ir_tutucu")[0], "kopru", "metal_dark", (14, 0, kz), "ic")
    par("kor_gobek", A.part("kor_gobek")[0], "kopru", "metal_dark", (0, 14, 20), "govde", kip="faz1")
    par("pencere_tapa", A.part("pencere_tapa")[0], "kopru", "tpu", (0, 16, kz), "govde", kip="faz1")
    bp = {"enkoder": (0, 0, kz + 18), "enkoder_somunu": (0, 0, kz + 50), "tir_lens": (34, 0, kz), "ir_yildiz": (24, 0, kz)}
    for k, m, mat in K.bridge_parts():
        no, ad, mz, nt = bilgi(k)
        D.ekle(D.mesh(m, 0.02), "kopru", "cam" if mat == "glass" else mat, no, ad, mz, nt, bp[k], "kapak" if k == "enkoder_somunu" else "ic")
    D.ekle(D.mesh(S.m_cyl((P.CROWN_X + 8.4, 0, P.CROWN_TOP - 1.6), (P.CROWN_X + 8.4, 0, P.CROWN_TOP - 0.12), 0.95), 0), "kopru", "accent", "", "taç işareti", "", "", (0, 0, kz + 62), "kapak")
    for s in (1, -1):
        hw, sc = K.hinge_hw(s)
        for k, m, _ in hw:
            pt = (62, 0, kz) if k.startswith("M5_konik") else (-26, 0, kz) if k.startswith("M5_somun") else (0, 0, 22)
            D.ekle(D.mesh(m, 0.02), "kopru", "steel", "", vida_ad(k), "vida", "", pt, "vida")
        for k, (h, b), *_ in sc:
            D.ekle(D.mesh(h + b, 0.02), "kopru", "steel", "", vida_ad(k), "vida", "önden, maske takılmadan önce", (74, 0, kz), "vida")
    for k, (h, b), *_ in K.bridge_screws():
        D.ekle(D.mesh(h + b, 0.02), "kopru", "steel", "", vida_ad(k), "vida", "", (58, 0, kz + 34), "vida")
    # ---------------- catal
    fz = 84
    par("catal", A.part("catal")[0], "catal", "metal", (-6, 0, fz), kip="kafa")
    g = M.HEAD_G

    def govde_kes(m, g_):
        cut = S.m_prism([tuple(M.ept(a, b, g_)) for a, b in ((-5, -8), (g_.FL0 + 0.05, -8), (g_.FL0 + 0.05, 14), (-5, 14))], "y", -30, 30)
        return m ^ cut
    par("catal_kapak", govde_kes(A.part("catal_kapak")[0], g), "catal", "tpu", (12, 0, fz + 24), "kapak", kip="kafa")
    gk = KK.geo()
    par("kask_catal", A.part("kask_catal")[0], "catal", "metal", (-6, 0, fz), kip="kask")
    par("kask_catal_kapak", govde_kes(A.part("kask_catal_kapak")[0], gk), "catal", "tpu", (30, 0, fz + 10), "kapak", kip="kask")
    ta = D.mesh(M.plug_at(1), 0.02)
    tb = D.mesh(M.plug_at(-1), 0.02)
    for a, s in ((ta, 1), (tb, -1)):
        no, ad, mz, nt = bilgi("tapa")
        D.ekle(a, "catal", "tpu", no, ad, mz, nt, (-6, s * 40, fz), "govde", gr=dep.get(no, 0))
    hw, sc = K.fork_hw()
    dk = [gk.PU[0] - P.PU[0], 0, gk.PU[1] - P.PU[1]]
    Th = np.vstack([KK.pose(), [0, 0, 0, 1.0]])
    for k, m, _ in hw + [(k, h + b, "steel") for k, (h, b), *_ in sc]:
        s = 1 if k.endswith("_1") else -1
        a = D.mesh(m, 0.02)
        if k.startswith(("M5_genis_dis", "M5_konik_ust", "M5_somun_ust")):
            y = {"M5_genis_dis": 20, "M5_konik_ust": 26, "M5_somun_ust": 34}[k.rsplit("_", 1)[0]]
            D.ekle(a, "cekirdek", "steel", "", vida_ad(k) if "somun" not in k or s < 0 else "M5 fiberli somun · sol topuz içinde", "vida", "", (-30, s * y, 118), "vida")
        elif k.startswith("M3x12"):
            D.ekle(a, "catal", "steel", "", vida_ad(k), "vida", "indirildiğinde hep aynı açıda durdurur", (24, 0, fz), "vida", kip="kafa")
            D.ekle(a, "catal", "steel", "", vida_ad(k), "vida", "indirildiğinde hep aynı açıda durdurur", (24, 0, fz), "vida", kip="kask", T=Th)
        elif k.startswith(("M5x20", "M5_genis_ic")):
            y = 12 if k.startswith("M5_genis") else -13
            Tk = np.eye(4)
            Tk[:3, 3] = dk
            D.ekle(a, "catal", "steel", "", vida_ad(k), "vida", "başı kolun iç yüzüne gömülü" if y < 0 else "", (-6, s * y, fz), "vida", kip="kafa")
            D.ekle(a, "catal", "steel", "", vida_ad(k), "vida", "başı kolun iç yüzüne gömülü" if y < 0 else "", (-6, s * y, fz), "vida", kip="kask", T=Tk)
        else:
            y = {"M4_genis": 10, "M4_konik": 22, "M4_somun": -8, "M4x12_catal": 32}[k.rsplit("_", 1)[0]]
            D.ekle(a, "catal", "steel", "", vida_ad(k), "vida", "", (-3, s * y, fz - 10), "vida")
    # ---------------- cekirdek + bantlar
    cz = 118
    par("cekirdek", A.part("cekirdek")[0], "cekirdek", "metal", (-30, 0, cz))
    par("ped", A.part("ped")[0], "cekirdek", "tpu", (-66, 0, cz), "kapak", kip="kafa")
    par("topuz", A.part("topuz")[0], "cekirdek", "metal_dark", (-30, -44, cz))
    par("topuz_sol", A.part("topuz_sol")[0], "cekirdek", "metal_dark", (-30, 44, cz))
    par("kablo_bandi", A.part("kablo_bandi")[0], "kayis", "tpu", (-40, 40, cz), kip="kafa")
    par("bant_ic_kapak", A.part("bant_ic_kapak")[0], "kayis", "tpu", (-62, 22, cz), "kapak", kip="kafa")
    par("sag_kanat", A.part("sag_kanat")[0], "cekirdek", "tpu", (-40, -36, cz))
    par("ust_baglanti", A.part("ust_baglanti")[0], "cekirdek", "tpu", (-40, 0, cz + 24), kip="kafa")
    par("yuva_tapa", A.part("yuva_tapa")[0], "cekirdek", "tpu", (-40, 0, cz - 26), kip="kafa")
    st = A.straps()
    D.ekle(D.mesh(st[0][0], 0.06), "kayis", "strap", "", "30 mm lastik kayış", "satın alınan", "", (-60, -46, cz), "kayis", kip="kafa")
    D.ekle(D.mesh(st[1][0], 0.06), "kayis", "strap", "", "25 mm tepe kayışı", "satın alınan", "", (-40, 0, cz + 44), "kayis", kip="kafa")
    # kask takimi (cekirdek cercevesinde olanlar cekirdek grubuyla tasinir)
    inv = lambda m: m.transform(np.linalg.inv(Th)[:3])
    par("kask_ped", inv(A.part("kask_ped")[0]), "cekirdek", "tpu", (-66, 0, cz), "kapak", kip="kask")
    par("kanca_on", KK.front_hook("M"), "cekirdek", "metal_dark", (-40, 0, cz - 26), kip="kask")
    a = D.mesh(S.mirror_y(A.part("sag_kanat")[0]))
    no, ad, mz, nt = bilgi("sag_kanat")
    D.ekle(a, "cekirdek", "tpu", no, ad, mz, "kaskta isteğe bağlı 30 mm yan kayış için", (-40, 36, cz), "govde", kip="kask", gr=dep.get(no, 0))
    par("kablo_bandi", A.part("kask_bant")[0], "kayis", "tpu", (0, 0, 70), kip="kask")
    par("bant_ic_kapak", A.part("kask_bant_kapak")[0], "kayis", "tpu", (0, 0, 50), "kapak", kip="kask")
    s_, pe, te, ne = KK.rear_strap()
    z = -te / np.linalg.norm(te)
    x = -ne / np.linalg.norm(ne)
    o = pe - z * 20.0 + ne * 0.6
    par("kanca_arka", KK.strap_hook("M").transform(np.c_[x, np.cross(z, x), z, o]), "kayis", "metal_dark", (-40, 0, -10), kip="kask")
    D.ekle(D.mesh(s_, 0.06), "kayis", "strap", "", "30 mm lastik kayış", "satın alınan", "", (-36, 0, 10), "kayis", kip="kask")
    # ---------------- arka modul (yerel cercevede; dunya konumu gruba verilir)
    rp = {"arka_kabuk": 78, "arka_taban": 0, "batarya_kapagi": 34, "usb_tapa": 78}
    for k in RR.PARTS:
        m, mat = A.part(k)
        if k.startswith("yastik"):
            pt = (0, 0, -30)
        elif k == "usb_tapa":
            pt = (0, -26, 78)
        else:
            pt = (0, 0, rp[k])
        par(k, m, "arka", mat, pt, "kapak" if k in ("arka_kabuk", "usb_tapa") else "govde" if k.startswith("yastik") else "ic")
    pz = {"pi5": 26, "sogutucu": 40, "gpio_yuva": 40, "gpio_teller": 46, "hucre": 18, "anahtar": 60}
    for k, m, mat in K.rear_parts():
        no, ad, mz, nt = bilgi(k)
        D.ekle(D.mesh(m, 0.02), "arka", mat, no, ad, mz, nt, (0, 0, pz.get(k, 50)), "ic")
    for k, m, _ in K.rear_inserts():
        D.ekle(D.mesh(m, 0.02), "arka", "brass", "", vida_ad(k), "vida", "lehim havyasıyla basılır", (0, 0, 70 if "kabuk" in k else 6 if "pi" in k else 2), "vida")
    for k, (h, b), *_ in K.rear_screws():
        pt = (0, 0, -46) if k.startswith("M3x8h") else (0, 0, 38) if "pi" in k else (0, 0, 46) if "kapak" in k else (0, -20, 60)
        D.ekle(D.mesh(h + b, 0.02), "arka", "steel", "", vida_ad(k), "vida", "", pt, "vida")
    # ---------------- kablolar
    for ipd in (58.0, 61.0, 64.0, 67.0, 70.0):
        for m, mat, n in KG.hepsi(ipd):
            if n in ("ffc_L_0", "ffc_R_0", "ffc_L_1", "ffc_R_1", "tel_L_0", "tel_R_0", "tel_L_1", "tel_R_1"):
                D.ekle(D.mesh(m, 0.02), "on", mat, "", "kamera şeridi" if mat == "ffc" else "ekran telleri", "kablo", "", (0, 0, 0), "kablo", ipd=ipd, **({"f2": 1} if "_L_" in n else {}))
    SARILI = ("ffc_L_2", "ffc_R_2", "ffc_L_3", "ffc_R_3", "tel_2", "tel_3", "ffc_L_7", "ffc_R_7")      # montajda siyah asetat bantla sarilan yerler
    ilm = ("ffc_L_3", "ffc_R_3", "tel_3")                              # mafsal ilmegi: goruntuleyicide egriden cizilir
    for m, mat, n in KG.hepsi(64.0):
        if n[:5] in ("tel_L", "tel_R") or n in ("ffc_L_0", "ffc_R_0", "ffc_L_1", "ffc_R_1"):
            continue
        if n in ilm:                                                  # ilmegin cekirdek icinde kalan (kaldirirken kimildamayan) ucu
            m = m ^ S.m_box(-45, -14, -20, 20, 36, 60.2)
        gr = "on" if n in ("ffc_L_2", "ffc_R_2", "tel_2") else "sabit"
        mat, sr = ("black", ", siyah bantlı") if n in SARILI else (mat, "")
        D.ekle(D.mesh(m, 0.02), gr, mat, "", ("kamera şeridi" if n.startswith("ffc") else "tel demeti (22 tel)") + sr, "kablo", "", (0, 0, 0), "kablo", kip="kafa", **({"f2": 1} if "_L_" in n else {}))
    for m, _, n in KG.hepsi(64.0, kask=True):
        if n.startswith(("tel_L", "tel_R")) or n in ("ffc_L_0", "ffc_R_0", "ffc_L_1", "ffc_R_1", "ffc_L_3", "ffc_R_3", "tel_3"):
            continue
        ag = S.m_box(-9, 60, -20, 20, 30, 92)                          # kaskta bant, kablo C07'nin icine girene kadar surer
        parca = [(m ^ ag, True), (m - ag, False)] if n in ("ffc_L_4", "ffc_R_4", "tel_4", "ffc_L_5", "ffc_R_5", "tel_5") else [(m, n in SARILI)]
        for q, sar in parca:
            if q.is_empty() or q.volume() < 0.5:
                continue
            mat, sr = ("black", ", siyah bantlı") if sar else ("ffc" if n.startswith("ffc") else "wire", "")
            D.ekle(D.mesh(q, 0.02), "on" if n in ("ffc_L_2", "ffc_R_2", "tel_2") else "sabit", mat, "", ("kamera şeridi" if n.startswith("ffc") else "tel demeti (22 tel)") + sr, "kablo", "", (0, 0, 0), "kablo", kip="kask", **({"f2": 1} if "_L_" in n else {}))
    # ---------------- kafa ve kask
    D.ekle(D.mesh(G.head_mesh(2.0), 0.12, 60), "kafa", "skin", "", "deneme kafası", "", "ölçü için; senin kafan değil", (0, 0, 0), "kafa")
    D.ekle(D.mesh(KK.helmet_mesh(1.8), 0.12, 40), "kask", "kask", "", "örnek kask", "", "28 mm dışarıda düz kabuk; gerçek kaskta denenmedi", (0, 0, 0), "kask", kip="kask")
    # ---------------- kaldirma egrileri
    eg = {}
    for kask in (False, True):
        q = {}
        for ne in ("serit", "dil"):
            L = []
            for t in range(0, 121, 10):
                p, r = I.egri(t, kask, ne)
                L.append([[round(float(a), 2), round(float(b), 2)] for a, b in p])
            q[ne] = L
        eg["kask" if kask else "kafa"] = q
    Rm = np.vstack([RR._place(RR.origin_x()), [0, 0, 0, 1.0]])
    Km = np.vstack([KK.module_pose(), [0, 0, 0, 1.0]])
    r12 = lambda T: [round(float(x), 5) for x in np.asarray(T)[:3].ravel()]
    J = {"ag": D.ag, "ins": D.ins, "egri": eg, "dilW": [round(float(M._flap_w(np.array([s]))[0]), 2) for s in np.arange(0, 60, 1.0)],
         "HY": P.HY, "HZ": P.HZ, "IPD0": P.IPD_NOM, "ARM_R": P.ARM_R, "PHI0": P.ARM_PHI0, "PU": {"kafa": list(P.PU), "kask": list(gk.PU)}, "PL": list(P.PL),
         "Tcek": {"kask": r12(Th)}, "Tark": {"kafa": r12(Rm), "kask": r12(Km)}}
    raw = b"".join(D.blob)
    gz = gzip.compress(raw, 9)
    os.makedirs(W, exist_ok=True)
    json.dump(J, open(os.path.join(W, "veri.json"), "w"), ensure_ascii=False, separators=(",", ":"))
    open(os.path.join(W, "veri.bin.gz"), "wb").write(gz)
    print("ag", len(D.ag), "yerlesim", len(D.ins), "ucgen", D.tri, "ham", round(len(raw) / 1e6, 2), "MB  gz", round(len(gz) / 1e6, 2), "MB  json", round(os.path.getsize(os.path.join(W, "veri.json")) / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
