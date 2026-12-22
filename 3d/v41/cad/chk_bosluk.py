"""Bosluk raporu: satin alinan her parcanin cevresindeki basili parcalara en yakin noktalari (FDM payi icin).
0'a yakin temaslar iki turludur: oturma yuzu (bilerek) ya da payi unutulmus kose. Liste elle okunur."""
import sys
import numpy as np
import trimesh
from scipy.spatial import cKDTree
import p41 as P
import sdfk as S
import asm as A
import komp as K
import rear as RR

LIM = 0.45


def ornek(m, n):
    t = S.to_t(m)
    p, f = trimesh.sample.sample_surface(t, n, seed=1)
    return np.asarray(p), np.asarray(t.face_normals[f])


def tara(alinan, basili, bas):
    tree = {}
    for k, m in basili:
        n = int(min(900000, max(60000, m.surface_area() * 14)))
        p, nr = ornek(m, n)
        tree[k] = (cKDTree(p), p, nr, m.bounding_box())
    for k, m in alinan:
        p, nr = ornek(m, int(min(150000, max(8000, m.surface_area() * 25))))
        for kb, (t, q, nq, bb) in tree.items():
            b = m.bounding_box()
            if any(b[i] > bb[i + 3] + 0.6 or bb[i] > b[i + 3] + 0.6 for i in range(3)):
                continue
            d, i = t.query(p, distance_upper_bound=0.8)
            ok = np.isfinite(d)
            ok &= np.where(ok, np.sum(nr * nq[np.minimum(i, len(nq) - 1)], axis=1) < -0.2, False)      # yuzler birbirine baksin
            if not ok.any():
                continue
            P_, D = p[ok], d[ok]
            o = np.argsort(D)
            kum = []
            otur = P_[D < 0.06]                                  # oturma yuzleri: bilerek temas, atla
            to = cKDTree(otur) if len(otur) else None
            for j in o:
                if D[j] > LIM:
                    break
                if D[j] < 0.06 or (to is not None and to.query(P_[j])[0] < 1.2):
                    continue
                if all(np.linalg.norm(P_[j] - x) > 5.0 for _, x in kum):
                    kum.append((float(D[j]), P_[j]))
                if len(kum) >= 8:
                    break
            if kum:
                print(f"[{bas}] {k:16s} ~ {kb:14s} " + "  ".join(f"{a:.2f}@({x[0]:.1f},{x[1]:.1f},{x[2]:.1f})" for a, x in kum))


def main(a):
    a = a or ["tup", "kopru", "arka"]
    if "tup" in a:
        tara([(k, m) for k, m, _ in K.tube_parts()] + [(k, h + b) for k, (h, b), *_ in K.tube_screws()], [(k, A.part(k)[0]) for k in A.TUBE], "tup")
    if "kopru" in a:
        al = [(k, m) for k, m, _ in K.bridge_parts()] + [(k, h + b) for k, (h, b), *_ in K.bridge_screws()]
        for s in (1,):
            hw, sc = K.hinge_hw(s)
            al += [(k, m) for k, m, _ in hw] + [(k, h + b) for k, (h, b), *_ in sc]
        hw, sc = K.fork_hw()
        al += [(k, m) for k, m, _ in hw] + [(k, h + b) for k, (h, b), *_ in sc]
        bs = [(k, A.part(k)[0]) for k in ("kopru_govde", "kopru_kapak", "tac", "ir_tutucu", "yuz_maske", "catal", "catal_kapak", "cekirdek", "topuz", "topuz_sol")] + [("orta_L", A.place_tube(A.part("orta")[0], 1, 64.0))]
        tara(al, bs, "kopru")
    if "arka" in a:
        al = [(k, m) for k, m, _ in K.rear_parts()] + [(k, h + b) for k, (h, b), *_ in K.rear_screws()]
        tara(al, [(k, A.part(k)[0]) for k in ("arka_kabuk", "arka_taban", "batarya_kapagi", "usb_tapa")], "arka")


if __name__ == "__main__":
    main(sys.argv[1:])
