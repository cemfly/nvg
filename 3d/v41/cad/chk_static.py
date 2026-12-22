"""Sabit cakisma kontrolu: basili parcalar + satin alinan parcalar + butun vida / pul / somun, tum ciftler."""
import re
import sys
import numpy as np
import p41 as P
import sdfk as S
import asm as A
import komp as K

# bilerek ic ice olanlar: (desen, desen, izinli hacim mm3)
OK = [
    (r"^M\d.*", r"^ins_.*", 60), (r"^M5x30.*", r"^M5_somun_.*", 60), (r"^M5x20.*", r"^M5_somun_ust.*", 60), (r"^M4x12.*", r"^M4_somun.*", 40),
    (r"^ins_.*", r"^(orta|arka_kabuk|arka_taban).*", 17.5),          # insert ezilme payi
    (r"^M2.5x16_yigin.*", r"^orta.*", 9), (r"^siperlik.*", r"^orta.*", 0.6), (r"^(mercek_halka|ara_halka).*", r"^goz_mercegi.*", 16), (r"^pi5$", r"^gpio_yuva$", 40), (r"^M2x4_ekran.*", r"^ekran.*", 5),
    (r"^M2.5x8_kopru.*", r"^kopru_govde", 8), (r"^M3x12_dayama", r"^catal$", 20), (r"^M2x5h.*", r"^anahtar", 12),
    (r"^mercek_halka.*", r"^kovan.*", 4),                            # ezilme kaburgasi
    (r"^ir_tutucu", r"^kopru_.*", 4),
    (r"^(catal_kapak|ped|kablo_bandi|bant_ic_kapak|sag_kanat|ust_baglanti|yuva_tapa|goz_lastigi|on_lastik|tapa|pencere_tapa|yuz_maske|usb_tapa).*", r".*", 6), (r"^yastik.*", r"^(arka_taban|M3x8h).*", 45), (r"^arka_taban", r"^pi5", 0.3),   # TPU siki gecme
    (r"^(tepe|kayis_sag)$", r"^(ust_baglanti|sag_kanat|yastik.*|arka_taban)$", 60),      # kumas kayis: yarikta egilir, yastiga yaslanir
    (r"^tac$", r"^enkoder$", 6), (r"^lens.*", r"^kamera.*", 999), (r"^enkoder_somunu", r"^enkoder$", 60),
]


def allowed(a, b, v):
    for p, q, lim in OK:
        if (re.match(p, a) and re.match(q, b)) or (re.match(p, b) and re.match(q, a)):
            return v <= lim, lim
    return v <= 0.05, 0.05


def bb(m):
    b = m.bounding_box()
    return np.array(b[:3]), np.array(b[3:])


def pairs(objs, tag="", verbose=True):
    bbs = [bb(m) for _, m in objs]
    n = bad = near = 0
    out = []
    for i in range(len(objs)):
        for j in range(i + 1, len(objs)):
            if np.any(bbs[i][0] > bbs[j][1]) or np.any(bbs[j][0] > bbs[i][1]):
                continue
            n += 1
            v = (objs[i][1] ^ objs[j][1]).volume()
            if v > 0.02:
                ok, lim = allowed(objs[i][0], objs[j][0], v)
                if not ok:
                    q = objs[i][1] ^ objs[j][1]
                    out.append((v, objs[i][0], objs[j][0], [round(x, 1) for x in q.bounding_box()]))
                    bad += 1
    if verbose:
        print(f"[{tag}] {len(objs)} kati, {n} cift, izinsiz cakisma: {bad}")
        for v, a, b, q in sorted(out, reverse=True)[:40]:
            print(f"   {v:8.2f} mm3  {a}  x  {b}   {q}")
    return out


def front_objs(ipd=64.0, phase=2, lift=0.0):
    o = []
    sides = (1, -1) if phase == 2 else (-1,)
    for s in sides:
        n = "L" if s > 0 else "R"
        T = lambda m: A.place_tube(m, s, ipd)
        for k in A.TUBE:
            o.append((f"{k}_{n}", T(A.part(k)[0])))
        for k, m, _ in K.tube_parts() + K.tube_inserts():
            o.append((f"{k}_{n}", T(m)))
        for k, (h, b), *_ in K.tube_screws():
            o.append((f"{k}_{n}", T(h + b)))
    for s in (1, -1):
        hw, sc = K.hinge_hw(s)
        o += [(k, m) for k, m, _ in hw] + [(k, h + b) for k, (h, b), *_ in sc]
    if phase == 1:
        o.append(("kor_gobek", A.part("kor_gobek")[0]))
        o.append(("pencere_tapa", A.part("pencere_tapa")[0]))
    for k in ("kopru_govde", "kopru_kapak", "yuz_maske", "tac", "ir_tutucu"):
        o.append((k, A.part(k)[0]))
    o += [(k, m) for k, m, _ in K.bridge_parts()] + [(k, h + b) for k, (h, b), *_ in K.bridge_screws()]
    import mount as M
    for k in ("catal", "catal_kapak"):
        o.append((k, A.part(k)[0]))
    o += [("tapa_1", M.plug_at(1)), ("tapa_-1", M.plug_at(-1))]
    hw, sc = K.fork_hw()
    fixed = r"^(M5_genis|M5_konik_ust|M5_somun_ust)"
    mv = [(k, m) for k, m, _ in hw if not re.match(fixed, k)] + [(k, h + b) for k, (h, b), *_ in sc]
    fx = [(k, m) for k, m, _ in hw if re.match(fixed, k)] + [(k, A.part(k)[0]) for k in A.FIXED]
    o += mv
    if lift:
        o = [(k, A.lifted(m, lift)) for k, m in o if k != "catal_kapak"]
    return o, fx


def cable_check(ipd):
    """serit yollari basili parcalardan gecmemeli (yumusak TPU'ya 25 mm3'e kadar deger)."""
    import cables as CB
    import rear as RR
    a, b = front_objs(ipd)
    objs = [(k, m) for k, m in a + b if not re.match(r"^(kamera|ekran)", k)]
    objs += [(k, RR.world(m)) for k, m in rear_objs() if not re.match(r"^pi5", k)]
    bad = 0
    print(f"[seritler IPD {ipd:.0f}]")
    for n, r in CB.solids(ipd) + CB.wire_solids(ipd):
        lo, hi = bb(r)
        for k, m in objs:
            l2, h2 = bb(m)
            if np.any(lo > h2) or np.any(l2 > hi):
                continue
            q = r ^ m
            if q.volume() > (25.0 if re.match(r"^(catal_kapak|ped|kablo_bandi|bant_ic_kapak)", k) else 1.0):
                bad += 1
                print(f"   {q.volume():7.1f} mm3  {n} x {k}  {[round(x,1) for x in q.bounding_box()]}")
    print("   serit cakismasi:", bad)


def rear_objs():
    import rear as RR
    o = [(k, A.part(k)[0]) for k in RR.PARTS]
    o += [(k, m) for k, m, _ in K.rear_parts() + K.rear_inserts()]
    o += [(k, h + b) for k, (h, b), *_ in K.rear_screws()]
    return o


if __name__ == "__main__":
    w = sys.argv[1:] or ["front", "rear"]
    if "front" in w:
        for ipd in (64.0, 58.0, 70.0):
            a, b = front_objs(ipd)
            pairs(a + b, f"on unite IPD {ipd:.0f}")
        a, b = front_objs(64.0, 1)
        pairs(a + b, "on unite Faz 1")
    if "cable" in w:
        for ipd in (64.0, 58.0, 70.0):
            cable_check(ipd)
    if "rear" in w:
        pairs(rear_objs(), "arka modul")
        # baglantilar: bant, kanat, kayislar x arka modul (dunya cercevesi)
        import rear as RR
        ob = [(k, RR.world(m)) for k, m in rear_objs()]
        bn = [(k, A.part(k)[0]) for k in ("cekirdek", "ped", "kablo_bandi", "bant_ic_kapak", "sag_kanat", "ust_baglanti")] + [(k, m) for m, _, k in A.straps()]
        pairs(ob + bn, "arka modul + bantlar")
