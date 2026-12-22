"""Katman katman kontrol: desteksiz basilacak parcalarda havada baslayan ada var mi, bir onceki katmandan ne kadar tasiyor?
Her STL baski yonunde 0.12 / 0.16 mm katmanlara kesilir. ada: altinda hic malzeme olmayan yeni bolge. kopru: onceki katmandan 1.2 mm'den
fazla uzaktaki bolgenin en genis yeri (iki ucundan tutunan kisa kopruler normaldir)."""
import glob
import os
import sys
import numpy as np
import manifold3d as mf
import trimesh
import chk_stl as CS

HERE = os.path.dirname(os.path.abspath(__file__))
STL = os.path.normpath(os.path.join(HERE, "..", "stl"))


def cs_size(c):
    b = c.bounds()
    return b[2] - b[0], b[3] - b[1], (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def main(pat):
    bad = 0
    for p in sorted(glob.glob(f"{STL}/*.stl") + glob.glob(f"{STL}/kask/*.stl") + glob.glob(f"{STL}/kuponlar/*.stl")):
        n = os.path.relpath(p, STL)[:-4]
        if pat and not any(x in n for x in pat):
            continue
        t = trimesh.load(p)
        t.merge_vertices(digits_vertex=5)
        m = mf.Manifold(mf.Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))
        lh = 0.16 if "TPU" in n else 0.12
        z1 = float(t.bounds[1][2])
        zs = np.r_[0.1, np.arange(0.2 + lh / 2, z1, lh)]
        prev = None
        adalar, kopru = [], []
        for z in zs:
            c = m.slice(float(z))
            if prev is not None:
                for q in c.decompose():
                    if q.area() > 0.08 and (q ^ prev).area() < 1e-4:
                        sx, sy, cx, cy = cs_size(q)
                        adalar.append((round(float(z), 2), round(cx, 1), round(cy, 1), round(q.area(), 1)))
                far = c - prev.offset(1.2, mf.JoinType.Round, 2.0, 16)
                for q in far.decompose():
                    if q.area() > 0.3:
                        sx, sy, cx, cy = cs_size(q)
                        kopru.append((round(max(sx, sy), 1), round(min(sx, sy), 1), round(float(z), 1), round(cx), round(cy)))
            prev = c
        sup = n.startswith(CS.SUP)
        kopru.sort(reverse=True)
        d = "destekli" if sup else ("TAMAM" if not adalar else "ADA VAR")
        bad += (not sup) and bool(adalar)
        print(f"{n:34s} {d:9s} ada {len(adalar)} {adalar[:4]}  uzak bolge {len(kopru)} {kopru[:4]}")
    print("SONUC: desteksiz parcalarda ada olan:", bad)


if __name__ == "__main__":
    main(sys.argv[1:])
