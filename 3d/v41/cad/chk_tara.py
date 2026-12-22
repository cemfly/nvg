"""Kablo butun yonlerden gorunuyor mu? Kureye esit dagitilmis yonlerden dik bakis; gorunen kablo pikselleri 6 mm'lik hucrelere toplanir.
Kullanim: python3 chk_tara.py [kafa|kask|kalkik] [yon sayisi]"""
import sys
import numpy as np
import chk_gorunur as CG


BANTLI = ("ffc_L_2", "ffc_R_2", "ffc_L_3", "ffc_R_3", "tel_2", "tel_3", "ffc_L_7", "ffc_R_7")          # montajda siyah asetat bantla sarilan yerler: kopru cikisi - plaka, modul icindeki ilmek
ADI = lambda k: ("bantli_" + k) if ("bantli" in sys.argv and k in BANTLI) else k


def yonler(n):
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    f = np.pi * (1 + 5 ** 0.5) * k
    r = np.sqrt(1 - z * z)
    return np.c_[r * np.cos(f), r * np.sin(f), z]


def tara(objs, c, n=220, r=150.0, px=0.3, hucre=6.0):
    sc = CG.sahne(objs, "t")
    kab = np.array([CG.KAB(k) for k, _ in objs])
    H, toplam = {}, []
    for d in yonler(n):
        o, idx, pos = CG.bak(sc, objs, d, c, r, px)
        m = (idx >= 0) & kab[np.maximum(idx, 0)]
        toplam.append((float(m.sum()) * px * px, d))
        if not m.any():
            continue
        q = pos[m]
        g = np.floor(q / hucre).astype(int)
        u, inv, ct = np.unique(g, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        for j, (cell, a) in enumerate(zip(u, ct * px * px)):
            if a < 0.6:
                continue
            e = H.setdefault(tuple(cell), [0.0, None, None, 0])
            e[3] += 1
            if a > e[0]:
                e[0], e[1], e[2] = a, d, q[inv == j].mean(0)
    return H, toplam


if __name__ == "__main__":
    import goruntuler as GR
    import kablo_gorsel as KG
    w = sys.argv[1] if len(sys.argv) > 1 else "kafa"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 220
    if w == "kask":
        L = GR.kaskta()
        ob = [(k, m) for m, a, k in L if a not in ("ffc", "wire", "bant")] + [(ADI(k), m) for m, a, k in KG.hepsi(64.0, kask=True)]
        c = (-80, 0, 90)
        r = 230.0
    else:
        import asm as A
        import gorsel as G
        lift = 105.0 if w == "kalkik" else 0.0
        L = GR.on(lift=lift) + GR.arka() + A.straps()
        kb = GR.ilmekler(lift=lift) if lift else KG.hepsi(64.0)
        ob = [(k, m) for m, _, k in L] + [(ADI(o[2]), o[0]) for o in kb] + [("kafa", G.head_mesh(1.6))]
        c = (-85, 0, 40)
        r = 200.0
    H, T = tara(ob, c, n, r)
    a = np.array([t[0] for t in T])
    print(f"[{w}] {n} yon: ortalama {a.mean():.1f} mm2, en cok {a.max():.1f}, >5 mm2 olan yon {np.mean(a > 5) * 100:.0f}%, >20 olan {np.mean(a > 20) * 100:.0f}%")
    for t in sorted(T, key=lambda t: -t[0])[:6]:
        print("   en kotu yon", np.round(t[1], 2), round(t[0], 1))
    print("  hucre merkezi (dunya) | en cok mm2 | kac yonden | en kotu yon")
    for k, (m, d, q, s) in sorted(H.items(), key=lambda t: -t[1][0] * t[1][3])[:26]:
        print("  ", np.round(q, 0).astype(int), round(m, 1), s, np.round(d, 2))
