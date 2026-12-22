"""Kask takimi kontrolu: ayni cekirdek / bant / modul kasktaki yerinde; cakisma, egim, kaldirma, kablo yolu."""
import re
import sys
import numpy as np
import p41 as P
import sdfk as S
import asm as A
import komp as K
import mount as M
import rear as RR
import kask as KK
import chk_static as CS


def objs(ipd=64.0):
    """-> (kalkan kisim, sabit kisim) kask cercevesinde (dunya)."""
    a, _ = CS.front_objs(ipd)
    T = KK.pose()
    g = KK.geo()
    d = [g.PU[0] - P.PU[0], 0, g.PU[1] - P.PU[1]]
    skip = r"^(catal|catal_kapak|M5_genis|M5_konik_ust|M5_somun_ust|M5x20|M3x12)"
    mv = [(k, m) for k, m in a if not re.match(skip, k)]
    mv += [("kask_catal", A.part("kask_catal")[0]), ("catal_kapak", A.part("kask_catal_kapak")[0])]
    hw, sc = K.fork_hw()
    fx = []
    for k, m, _ in hw:
        if k.startswith(("M5_genis_ic",)):
            mv.append((k, m.translate(d)))
        elif k.startswith("M3x12"):
            mv.append((k, m.transform(T)))
        elif k.startswith(("M5_genis_dis", "M5_konik_ust", "M5_somun_ust")):
            fx.append((k, m.transform(T)))
    for k, (h, b), *_ in sc:
        if k.startswith("M5x20"):
            mv.append((k, (h + b).translate(d)))
    for k in ("cekirdek", "topuz", "topuz_sol", "sag_kanat"):
        fx.append((k, A.part(k)[0].transform(T)))
    fx.append(("sol_kanat", S.mirror_y(A.part("sag_kanat")[0]).transform(T)))
    fx += [("ped", A.part("kask_ped")[0]), ("kask_kanca_on", A.part("kask_kanca_on")[0].transform(T)), ("kablo_bandi", A.part("kask_bant")[0]), ("bant_ic_kapak", A.part("kask_bant_kapak")[0])]
    return mv, fx


CS.OK += [(r"^kask_kanca_on$", r"^cekirdek$", 0.3), (r"^sol_kanat$", r".*", 6), (r"^M3x12_dayama", r"^kask_catal$", 20), (r"^kask$", r"^(ped|kablo_bandi|bant_ic_kapak|sag_kanat|sol_kanat|yastik.*)", 1e9),
          (r"^kask$", r"^kask_kanca", 1e9)]
CS.OK.insert(0, (r"^arka_kabuk$", r"^kablo_bandi$", 40))          # bant kaskta agza daha yatik girer; TPU 1 mm kadar egilir

if __name__ == "__main__":
    for ipd in (64.0, 58.0, 70.0):
        mv, fx = objs(ipd)
        CS.pairs(mv + fx, f"kask, on unite IPD {ipd:.0f}")
    mod = [(k, KK.place_module(m)) for k, m in CS.rear_objs()]
    CS.pairs(mod + [f for f in fx if f[0] in ("kablo_bandi", "bant_ic_kapak")], "kask, modul + bant")
    hel = KK.helmet_mesh()
    for k, m in fx + mod:
        v = (m ^ hel).volume()
        if v > 0.5 and not k.endswith("kanat") and not CS.allowed("kask", k, v)[0]:      # kanatlar burada kafadaki egriyle cizili; kaska sarilir
            print("   kaskla cakisan:", k, round(v, 1))
    # kablolar
    obj = objs(64.0)
    obj = [(k, m) for k, m in obj[0] + obj[1] if not re.match(r"^(kamera|ekran)", k)] + [(k, m) for k, m in mod if not re.match(r"^pi5", k)]
    bad = 0
    for n, r in KK.cable_solids(64.0):
        lo, hi = CS.bb(r)
        for k, m in obj:
            l2, h2 = CS.bb(m)
            if np.any(lo > h2) or np.any(l2 > hi):
                continue
            q = r ^ m
            if q.volume() > (25.0 if re.match(r"^(catal_kapak|ped|kablo_bandi|bant_ic_kapak)", k) else 1.0):
                bad += 1
                print(f"   {q.volume():7.1f} mm3  {n} x {k}  {[round(x, 1) for x in q.bounding_box()]}")
    print("kask kablo cakismasi:", bad)
    for sd, nm in ((1, "sol"), (-1, "sag")):
        L, sg = KK.cable_len(sd)
        print(f"kask {nm} serit toplam {L:.0f} mm", sg)
    # butun on kanca boylari: sabit hal + egim + kaldirma (yalniz kanca x hareketliler)
    g = KK.geo()
    T = KK.pose()
    mv, _ = objs(64.0)
    ser = [(n, r) for n, r in KK.cable_solids(64.0) if n[:5] in ("ffc_L", "ffc_R") or n.startswith("tel")]
    for sz in "SML":
        for d_ in KK.INIS:
            r_ = round(KK.kenar_z(d_))
            h = KK.front_hook(sz, d_).transform(T)
            hb = CS.bb(h)
            worst = {"sabit": 0.0, "kablo": 0.0}
            for ad_, L_ in (("sabit", mv), ("kablo", ser)):
                for k, m in L_:
                    l2, h2 = CS.bb(m)
                    if not (np.any(hb[0] > h2) or np.any(l2 > hb[1])):
                        worst[ad_] = max(worst[ad_], (m ^ h).volume())
            eg = []
            for t in range(-15, 16, 3):                                         # kopru + tupler catalin altinda egilir
                v = 0.0
                for k, m in mv:
                    if re.match(r"^(kask_catal|catal_kapak|tapa|M4_konik|M5_genis_ic|M5x20|M3x12)", k):
                        continue
                    q = S.rot_about(m, "y", float(-t), (P.PL[0], 0, P.PL[1]))
                    l2, h2 = CS.bb(q)
                    if not (np.any(hb[0] > h2) or np.any(l2 > hb[1])):
                        v = max(v, (q ^ h).volume())
                if v > 0.3:
                    eg.append((t, round(v, 1)))
            ka = []
            for a in range(0, 121, 10):
                v = 0.0
                for k, m in mv:
                    if k == "catal_kapak":
                        continue
                    q = S.rot_about(m, "y", -float(a), (g.PU[0], 0, g.PU[1])) if a else m
                    l2, h2 = CS.bb(q)
                    if not (np.any(hb[0] > h2) or np.any(l2 > hb[1])):
                        v = max(v, (q ^ h).volume())
                if v > 0.3:
                    ka.append((a, round(v, 1)))
            print(f"kanca K04{sz} inis {d_:.0f} (kenar {r_} mm): sabit {worst['sabit']:.2f}  kablo {worst['kablo']:.2f}  egimde degen {eg}  kaldirmada degen {ka}", flush=True)
    # egim
    G = r"^(kask_catal|catal_kapak|tapa|M4_konik|M5_genis_ic|M5x20|M3x12)"
    for ipd in (58.0, 70.0):
        mv, fx = objs(ipd)
        br = [(k, m) for k, m in mv if not re.match(G, k)]
        fk = [(k, m) for k, m in mv if re.match(G, k)] + fx
        for t in (-15, -10, -5, 0, 5, 10, 15):
            hit = []
            for k, m in fk:
                q = S.rot_about(m, "y", t, (P.PL[0], 0, P.PL[1]))
                lo, hi = CS.bb(q)
                for k2, m2 in br:
                    l2, h2 = CS.bb(m2)
                    if (lo > h2).any() or (l2 > hi).any():
                        continue
                    v = (q ^ m2).volume()
                    if v > 0.5 and not CS.allowed(k, k2, v)[0]:
                        hit.append((round(v, 1), k, k2))
            print(f"kask IPD {ipd:.0f} egim {t:+3d}: {len(hit)} {sorted(hit, reverse=True)[:3]}")
    # kaldirma
    for ipd in (58.0, 70.0):
        mv, fx = objs(ipd)
        mv = [(k, m) for k, m in mv if k != "catal_kapak"]
        fxs = fx + [("kask", hel)]
        fb = [CS.bb(m) for _, m in fxs]
        for a in range(0, 121, 15):
            tot = []
            for k, m in mv:
                q = S.rot_about(m, "y", -float(a), (g.PU[0], 0, g.PU[1])) if a else m
                lo, hi = CS.bb(q)
                for (fk_, fm), (l2, h2) in zip(fxs, fb):
                    if np.any(lo > h2) or np.any(l2 > hi):
                        continue
                    v = (q ^ fm).volume()
                    if v > 0.3 and not CS.allowed(k, fk_, v)[0]:
                        tot.append((round(v, 1), k, fk_))
            print(f"kask IPD {ipd:.0f} kaldirma {a:3d}: cakisma {len(tot)} {sorted(tot, reverse=True)[:3]}")
