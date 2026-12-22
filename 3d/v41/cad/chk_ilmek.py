"""Kaldirma boyunca serit ilmegi ve TPU dil baska bir parcaya giriyor mu? (ilmek.py'deki egrilerle)"""
import numpy as np
import p41 as P
import sdfk as S
import asm as A
import komp as K
import mount as M
import cables as CB
import ilmek as I


def seritler(lift, kask=False):
    """-> [(ad, kati)]: iki serit + tel demeti + TPU dil"""
    o = []
    Y = np.array([0, 1.0, 0])
    p, r = I.egri(lift, kask, "serit")
    q = [np.array([x, 0.0, z]) for x, z in p]
    o.append(("serit", CB.ribbon(q, Y, CB.FFC_W, 1.0), r))
    f, rf = I.egri(lift, kask, "dil")
    n = len(f) - 1
    # dil: genisligi boyunca degisir; dilim dilim
    ds = np.r_[0, np.cumsum(np.linalg.norm(np.diff(f, axis=0), axis=1))]
    m = S.mf.Manifold()
    for i in range(n):
        w = float(M._flap_w(np.array([(ds[i] + ds[i + 1]) / 2]))[0])
        m = m + CB.ribbon([np.array([x, 0.0, z]) for x, z in f[i:i + 2]], Y, 2 * w, M.FLAP_T)
    o.append(("TPU dil", m, rf))
    return o


def main():
    bad = 0
    for kask in (False, True):
        g = I.uclar(kask)[0]
        U = (g.PU[0], 0, g.PU[1])
        if kask:
            import kask as KK
            T = KK.pose()
            fx = [("cekirdek", A.part("cekirdek")[0].transform(T)), ("bant", A.part("kask_bant")[0])]
            fork = A.part("kask_catal")[0]
        else:
            fx = [("cekirdek", A.part("cekirdek")[0]), ("ust_baglanti", A.part("ust_baglanti")[0])]
            fork = A.part("catal")[0]
        for t in range(0, 121, 15):
            fk = S.rot_about(fork, "y", -t, U)
            r = []
            for n, m, rad in seritler(t, kask):
                for k, q in fx + [("catal", fk)]:
                    v = (m ^ q).volume()
                    # TPU dil ile TPU tepe baglantisi 105 derecenin ustunde birbirine yaslanir (yumusak - yumusak temas)
                    if v > (60.0 if k == "ust_baglanti" and n.startswith("TPU") else 12.0 if n.startswith("TPU") else 1.0):
                        r.append((n, k, round(v, 1), [round(x, 1) for x in (m ^ q).bounding_box()]))
            bad += bool(r)
            print(f"{'kask' if kask else 'kafa'} kaldirma {t:3d}: serit en kucuk yaricap {I.egri(t, kask, 'serit')[1]:.1f}, dil {I.egri(t, kask, 'dil')[1]:.1f} mm  carpma {r}", flush=True)
    print("SONUC ilmek:", "TAMAM" if not bad else f"{bad} konumda carpma")


if __name__ == "__main__":
    main()
