"""Kenar kalitesi: STL'lerdeki keskin kenar cizgileri duzgun mu, testere disi mi?
Keskin kenar (iki yuz arasi aci > 32 derece) zincirlerinde art arda ters yone donen koseler 'dis' sayilir.
Cikti: parca basina dis sayisi, dis genligi (mm) ve en yogun yerler. Kullanim: python3 chk_kenar.py [ad parcasi ...]"""
import glob
import os
import sys
import numpy as np
import trimesh
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
STL = os.path.normpath(os.path.join(HERE, "..", "stl"))


def teeth(t, ang=32.0, turn=28.0, amp=0.09):
    """-> (konum N,3 ; genlik N)"""
    t.merge_vertices(digits_vertex=4)
    sharp = t.face_adjacency_angles > np.radians(ang)
    e = t.face_adjacency_edges[sharp]
    nv = len(t.vertices)
    deg = np.bincount(e.ravel(), minlength=nv)
    nb = -np.ones((nv, 2), int)
    k = np.zeros(nv, int)
    for a, b in e:
        for u, v in ((a, b), (b, a)):
            if deg[u] == 2 and k[u] < 2:
                nb[u, k[u]] = v
                k[u] += 1
    V = t.vertices
    ok = np.where((deg == 2) & (nb[:, 1] >= 0))[0]
    d0, d1 = V[ok] - V[nb[ok, 0]], V[nb[ok, 1]] - V[ok]
    l0, l1 = np.linalg.norm(d0, axis=1), np.linalg.norm(d1, axis=1)
    good = (l0 > 1e-4) & (l1 > 1e-4)
    cs = np.ones(len(ok))
    cs[good] = (d0[good] * d1[good]).sum(1) / (l0[good] * l1[good])
    th = np.degrees(np.arccos(np.clip(cs, -1, 1)))
    # genlik: kosenin komsu kirisine uzakligi
    ch = V[nb[ok, 1]] - V[nb[ok, 0]]
    L = np.linalg.norm(ch, axis=1)
    h = np.linalg.norm(np.cross(d0, ch), axis=1) / np.maximum(L, 1e-6)
    bend = np.zeros((nv, 3))
    bend[ok] = np.where(good[:, None], d1 / np.maximum(l1, 1e-6)[:, None] - d0 / np.maximum(l0, 1e-6)[:, None], 0)
    zig = np.zeros(len(ok), bool)
    for j in (0, 1):
        q = nb[ok, j]
        zig |= (bend[ok] * bend[q]).sum(1) < -0.12                     # komsu kosede ters yone donus
    m = good & (th > turn) & zig & (h > amp) & (np.minimum(l0, l1) < 1.2)
    return V[ok][m], h[m]


def main(pat):
    tot = 0
    for p in sorted(glob.glob(f"{STL}/*.stl") + glob.glob(f"{STL}/kask/*.stl")):
        n = os.path.basename(p)[:-4]
        if pat and not any(x in n for x in pat):
            continue
        t = trimesh.load(p)
        q, h = teeth(t)
        tot += len(q)
        if len(q) == 0:
            print(f"{n:28s} dis    0")
            continue
        tr = cKDTree(q)
        c = np.array([len(x) for x in tr.query_ball_point(q, 3.0)])
        o, used = [], np.zeros(len(q), bool)
        for i in np.argsort(-c):
            if used[i]:
                continue
            near = tr.query_ball_point(q[i], 5.0)
            used[near] = True
            o.append(f"{np.round(q[i], 0).astype(int).tolist()}x{c[i]}")
            if len(o) == 5:
                break
        print(f"{n:28s} dis {len(q):4d}  genlik ort {h.mean():.2f} en cok {h.max():.2f}  {o}")
    print("TOPLAM dis", tot)


if __name__ == "__main__":
    main(sys.argv[1:])
