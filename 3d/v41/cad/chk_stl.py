"""Diskteki STL dosyalarini yeniden okuyup denetler: kapali ag, tek govde, tabla temasi, boyut, desteksiz alan, ince et."""
import glob
import os
import sys
import numpy as np
import manifold3d as mf
import trimesh
import chk_print as CP

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stl"))
SUP = ("B01", "B02", "C01", "C03", "R01", "kask/K02")                 # destekle basilacaklar (kilavuzda yazili)
KOPRU = {"R02_ic_sasi": 7.6, **{k: 4.0 for k in ("R04a_yastik_sol_ust_TPU", "R04b_yastik_sol_alt_TPU", "R04c_yastik_sag_ust_TPU", "R04d_yastik_sag_alt_TPU")}}                                    # iki ucu tutunan kisa kopruler (kayis ilmegi 24 mm, pencere ustleri 10 mm; yastiklarda Ø7.4 kapali cukurun tavani): erisim siniri
MAXB = 246.0                                                     # Bambu A1 tablasi 256 mm (en uzun parca: kablo bandi)

if __name__ == "__main__":
    pat = sys.argv[1:] or ["*.stl", "kask/*.stl", "kuponlar/*.stl"]
    files = sorted(sum((glob.glob(os.path.join(ROOT, p)) for p in pat), []))
    bad = 0
    for f in files:
        n = os.path.relpath(f, ROOT)[:-4]
        t = trimesh.load(f)
        m = mf.Manifold(mf.Mesh(np.asarray(t.vertices, np.float32), np.asarray(t.faces, np.uint32)))
        st = str(m.status()).split(".")[-1]
        b = t.bounds
        ok = t.is_watertight and t.is_winding_consistent and t.body_count == 1 and t.volume > 0 and abs(b[0][2]) < 1e-3 and (b[1] - b[0]).max() < MAXB and st == "NoError"
        a0, tot, ov = CP.overhang(m)
        far = [(round(o[0], 1), "z%.1f" % o[1], int(o[2]), int(o[3]), "%.0f mm2" % o[4]) for o in ov if o[0] > KOPRU.get(n, 3.4)]                  # 3.4 mm'ye kadar kisa cikintilar desteksiz (hepsi gizli yuzlerde)
        lim = 0.75 if "TPU" in n else 1.0
        pts, d, par = CP.thickness(m, 40000)
        thin = par & (d < lim)
        cl = [(k, np.round(c, 0).astype(int).tolist(), round(float(d[thin][np.linalg.norm(pts[thin] - c, axis=1) < 3].min()), 2)) for k, c in CP.cluster(pts[thin])[:3] if k >= 6] if thin.any() else []
        s = "destekli" if n.startswith(SUP) else ("TAMAM" if not far else "BAK")
        bad += (not ok) + (s == "BAK")
        print(f"{n:34s} {'saglam' if ok else 'BOZUK ' + st:8s} {np.round(b[1]-b[0],1).tolist()} taban {a0:6.0f} mm2 {s:9s} {far[:3] if s != 'TAMAM' else ''} ince {cl}", flush=True)
    print("dosya:", len(files), " sorunlu:", bad)
