"""Kutle ve agirlik merkezi. Basili parcalar: 3 cevre + %15 dolgu."""
import numpy as np
import p41 as P
import asm as A
import komp as K
import rear as RR
import sdfk as S

# satin alinanlar (g) [TEYIT: tartarak]
BUY = {"kamera": 30.0, "lens": 53.0, "ekran": 8.0, "goz_mercegi": 5.0, "ekran_fisi": 1.0,
       "enkoder": 7.0, "enkoder_somunu": 0.6, "tir_lens": 3.0, "ir_yildiz": 2.0,
       "pi5": 46.0, "sogutucu": 29.0, "hucre": 163.0, "gpio_yuva": 6.0, "gpio_teller": 5.0, "boost": 9.0, "bms": 5.0, "yuk_anahtari": 2.0,
       "ir_surucu": 1.5, "sarj_karti": 4.0, "anahtar": 1.5}
STEEL, BRASS = 7.85e-3, 8.5e-3


def frac(m):
    """ortalama et t = 2V/A; iki yuzde 1.26 mm (3 cizgi) dolu, arasi %15 dolgu. t <= 2.5 mm parca tam dolu basilir.
    (v4'teki formul eti 3 kat kalin sayip basili agirligi eksik gosteriyordu; burada duzeltildi.)"""
    t = 2 * m.volume() / max(m.surface_area(), 1e-9)
    sh = min(1.0, 2.52 / max(t, 1e-9))
    return min(1.0, sh + (1 - sh) * 0.15)


def cg(m):
    t = S.to_t(m)
    return np.asarray(t.center_mass)


def printed(k, m, mat):
    rho = P.TPU_RHO if mat == "tpu" else P.PLA_RHO
    f = frac(m) if not k.startswith("yastik") else 0.32          # yastik: 2 cevre + %10 gyroid (yumusak)
    return m.volume() * rho * f


def table(ipd=64.0):
    """-> [(ad, gram, dunya CG, grup)]"""
    out = []
    for s in (1, -1):
        T = lambda m: A.place_tube(m, s, ipd)
        for k in A.TUBE:
            m, mat = A.part(k)
            out.append((k, printed(k, m, mat), cg(T(m)), "tup"))
        for k, m, _ in K.tube_parts():
            out.append((k, BUY[k], cg(T(m)), "tup"))
        for k, (h, b), *_ in K.tube_screws():
            out.append((k, (h + b).volume() * STEEL, cg(T(h + b)), "tup"))
        for k, m, _ in K.tube_inserts():
            out.append((k, m.volume() * BRASS, cg(T(m)), "tup"))
        hw, sc = K.hinge_hw(s)
        for k, m, _ in hw:
            out.append((k, m.volume() * STEEL, cg(m), "kopru"))
        for k, (h, b), *_ in sc:
            out.append((k, (h + b).volume() * STEEL, cg(h + b), "kopru"))
    for k in ("kopru_govde", "kopru_kapak", "yuz_maske", "tac", "ir_tutucu"):
        m, mat = A.part(k)
        out.append((k, printed(k, m, mat), cg(m), "kopru"))
    for k, m, _ in K.bridge_parts():
        out.append((k, BUY[k], cg(m), "kopru"))
    for k, (h, b), *_ in K.bridge_screws():
        out.append((k, (h + b).volume() * STEEL, cg(h + b), "kopru"))
    import mount as M
    for k in ("catal", "catal_kapak"):
        m, mat = A.part(k)
        out.append((k, printed(k, m, mat), cg(m), "catal"))
    hw, sc = K.fork_hw()
    for k, m, _ in hw:
        out.append((k, m.volume() * STEEL, cg(m), "plaka" if k.startswith(("M5_genis_dis", "M5_konik_ust", "M5_somun_ust")) else "catal"))
    for k, (h, b), *_ in sc:
        out.append((k, (h + b).volume() * STEEL, cg(h + b), "catal"))
    for k in A.FIXED:
        m, mat = A.part(k)
        out.append((k, printed(k, m, mat), cg(m), "plaka"))
    for k in RR.PARTS:
        m, mat = A.part(k)
        out.append((k, printed(k, m, mat), cg(RR.world(m)), "arka"))
    for k, m, _ in K.rear_parts():
        out.append((k, BUY[k], cg(RR.world(m)), "arka"))
    for k, m, _ in K.rear_inserts():
        out.append((k, m.volume() * BRASS, cg(RR.world(m)), "arka"))
    for k, (h, b), *_ in K.rear_screws():
        out.append((k, (h + b).volume() * STEEL, cg(RR.world(h + b)), "arka"))
    return out


def group(t, names):
    g = [r for r in t if r[3] in names]
    w = sum(r[1] for r in g)
    c = sum(r[1] * r[2] for r in g) / w
    return w, c


if __name__ == "__main__":
    t = table()
    for nm, gs in (("iki tup", ("tup",)), ("kopru + menteseler", ("kopru",)), ("catal", ("catal",)), ("ON BIRIM (kalkan kisim)", ("tup", "kopru", "catal")),
                   ("cekirdek + ped + bantlar + topuz", ("plaka",)), ("ARKA MODUL", ("arka",)), ("TOPLAM (kayis ve kablo haric)", ("tup", "kopru", "catal", "plaka", "arka"))):
        w, c = group(t, gs)
        print(f"{nm:34s} {w:6.1f} g   agirlik merkezi x {c[0]:6.1f}  y {c[1]:5.1f}  z {c[2]:5.1f}")
    pr = {}
    for k, g, c, gr in t:
        if k in A._c:
            pr[k] = pr.get(k, 0) + g
    print("basili toplam", round(sum(pr.values()), 1), " satin alinan", round(sum(r[1] for r in t) - sum(pr.values()), 1))
    print({k: round(v, 1) for k, v in sorted(pr.items(), key=lambda q: -q[1])})
