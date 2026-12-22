"""Kablo istifi: iki serit ve tel demeti birbirinin icinden gecmiyor mu, kivrim yaricaplari yeterli mi?
(Basili parcalarla cakisma chk_static.py cable icinde ayni kati modellerle bakilir.)"""
import numpy as np
import cables as CB
import mount as M


def rmin(p):
    """cizginin en kucuk kivrim yaricapi (45 derece yassi katlar haric)."""
    p = np.asarray(p, float)
    d = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 0.05]
    p = p[d]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    q = np.arange(0, s[-1], 0.5)
    r = np.c_[[np.interp(q, s, p[:, k]) for k in range(3)]].T
    k = np.ones(7) / 7
    r = np.c_[[np.convolve(r[:, i], k, "valid") for i in range(3)]].T
    a, b = np.gradient(r, 0.5, axis=0), None
    b = np.gradient(a, 0.5, axis=0)
    c = np.linalg.norm(np.cross(a, b), axis=1) / np.maximum(np.linalg.norm(a, axis=1), 1e-6) ** 3
    i = int(np.argmax(c[2:-2])) + 2
    return 1 / max(c[i], 1e-6), r[i]


if __name__ == "__main__":
    bad = 0
    for ipd in (58.0, 64.0, 70.0):
        f = CB.solids(ipd)
        w = CB.wire_solids(ipd)
        L = [(n, m) for n, m in f if "_L_" in n]
        R = [(n, m) for n, m in f if "_R_" in n]
        for A_, B_, nm, lim in ((L, R, "sol serit x sag serit", 20.0), (L + R, w, "seritler x teller", 8.0)):      # 16 mm serit boyunca ~0.03 / ~0.05 mm: ust uste degen katlar
            for n, m in A_:
                for k, q in B_:
                    v = (m ^ q).volume()
                    if v > lim:
                        b = (m ^ q).bounding_box()
                        print(f"   IPD {ipd:.0f} {nm}: {v:6.1f} mm3  {n} x {k}  {[round(x, 1) for x in b]}")
                        bad += 1
    print("SONUC: istif cakismasi", bad)
    for side, nm in ((1, "sol"), (-1, "sag")):
        o = []
        for name, pts in CB.ffc(side, 64.0):
            if name.startswith(("mafsal", "cekirdek", "kablo", "kopru ->")):
                r, at = rmin(pts)
                o.append(f"{name} {r:.1f}")
        print(f"serit {nm} en kucuk kivrim yaricapi (mm):", " | ".join(o))
    print(f"catal kapagi dili en kucuk yaricap {M.poly_rmin(M.flap_line()):.1f} mm")
