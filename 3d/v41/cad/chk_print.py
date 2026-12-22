"""Baski kontrolu: et kalinligi + katman katman desteksiz alan. Baski yonleri burada tanimlidir (export da bunu kullanir)."""
import math
import sys
import numpy as np
import cv2
import trimesh
import p41 as P
import sdfk as S
import asm as A

import kask as KK
E1, E2 = P.FORK_E1, P.FORK_E2
# parca: (yukari bakan yon, aciklama, beklenen destek)
ORIENT = {
    "kovan": ((1, 0, 0), "goz ucu tablada", ""), "orta": ((-1, 0, 0), "on yuz tablada", ""), "siperlik": ((-1, 0, 0), "on bilezik tablada", ""),
    "tasiyici": ((1, 0, 0), "duz, borular yukari", ""), "mercek_halka": ((1, 0, 0), "duz", ""), "ara_halka": ((1, 0, 0), "duz", ""),
    "goz_lastigi": ((-1, 0, 0), "kovan tarafi tablada", ""), "on_lastik": ((-1, 0, 0), "on yuz tablada", ""), "tup_kapak": ((1, 0, 0), "dik, arka kenari tablada (tupun katman yonuyle ayni)", ""),
    "kopru_govde": ((0, 0, 1), "alt yuz (tuplere bakan) destekli", "alt yuz"), "kopru_kapak": ((-1, 0, 0), "on yuz tablada + 6 mm brim", "yalniz ic yuz"), "yuz_maske": ((-1, 0, 0), "gorunen yuz tablada", ""),
    "tac": ((0, 0, 1), "alt kenar tablada", ""), "ir_tutucu": ((1, 0, 0), "duz", ""), "kor_gobek": ((1, 0, 0), "duz", ""), "pencere_tapa": ((0, 1, 0), "ic yuzu tablada", ""),
    "catal": ((E2[0], 0, E2[1]), "sirt ustu: gorunen yuz yukari", "alt yuz"), "catal_kapak_duz": ((0, 0, -1), "gorunen yuz tablada", ""),
    "cekirdek": ((0, 0, 1), "alt kenar tablada, dik", "pilonlarin alti ve ust cerceve"), "ped_duz": ((0, 0, 1), "tene bakan yuz tablada, duz", ""),
    "kablo_bandi_duz": ((0, 0, 1), "gorunen yuz tablada", ""), "bant_ic_kapak_duz": ((0, 0, -1), "ic yuz tablada", ""),
    "kask_catal": ((KK.geo().E2[0], 0, KK.geo().E2[1]), "sirt ustu: gorunen yuz yukari", "alt yuz"),
    "kask_ped_duz": ((0, 0, 1), "kaska bakan yuz tablada, duz", ""), "kask_catal_kapak_duz": ((0, 0, -1), "gorunen yuz tablada", ""),
    "kask_kanca_on": ((0, 1, 0), "yan yatik: katmanlar J boyunca", ""), "kask_kanca_arka": ((0, 1, 0), "yan yatik: katmanlar J boyunca", ""),
    "sag_kanat_duz": ((0, 0, 1), "gorunen yuz tablada", ""), "ust_baglanti_duz": ((0, 0, 1), "gorunen yuz tablada", ""), "yuva_tapa_duz": ((0, 0, 1), "gorunen yuz tablada", ""),
    "topuz": ((0, -1, 0), "somun cebi tablada", ""), "tapa": ((0, -1, 0), "gorunen yuz tablada", ""),
    "arka_taban": ((0, 1, 0), "alt kenar tablada, dik + brim", ""), "arka_kabuk": ((0, 1, 0), "alt duvar tablada, dik", "yalniz ic tavan"),
    "batarya_kapagi": ((-P.RM_S, 0, -P.RM_C), "duz yuz tablada, duvarlar yukari", ""), "usb_tapa": ((0, 1, 0), "gorunen yuz tablada", ""),
    "yastik_sol_ust": ((P.RM_S, 0, -P.RM_C), "duz sirt tablada", ""), "yastik_sol_alt": ((P.RM_S, 0, -P.RM_C), "duz sirt tablada", ""),
    "yastik_sag_ust": ((-P.RM_S, 0, -P.RM_C), "duz sirt tablada", ""), "yastik_sag_alt": ((-P.RM_S, 0, -P.RM_C), "duz sirt tablada", ""),
}


def rot_up(u):
    u = np.array(u, float) / np.linalg.norm(u)
    z = np.array([0, 0, 1.0])
    v, c = np.cross(u, z), float(u @ z)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1, -1])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def to_bed(m, up):
    R = rot_up(up)
    m = m.transform(np.c_[R, np.zeros(3)])
    b = m.bounding_box()
    return m.translate([-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]]), R


def overhang(m, layer=0.2, px=0.12, angle=52.0):
    """desteksiz bolgeler: [(erisim mm, z, x, y, alan)] ; erisim = en yakin tasinan noktaya uzaklik."""
    b = m.bounding_box()
    W, Hh = int((b[3] - b[0]) / px) + 16, int((b[4] - b[1]) / px) + 16
    off = np.array([b[0], b[1]]) - 8 * px
    dil = layer * math.tan(math.radians(angle)) / px
    r = max(1, int(round(dil)))
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    prev, out, tot = None, [], 0.0
    area0 = 0.0
    for z in np.arange(layer / 2, b[5], layer):
        cs = m.slice(float(z))
        cur = np.zeros((Hh, W), np.uint8)
        pl = cs.to_polygons()
        if len(pl):
            cv2.fillPoly(cur, [np.round((np.asarray(p) - off) / px).astype(np.int32) for p in pl], 255)
        if prev is None:
            area0 = float((cur > 0).sum()) * px * px
        elif cur.any():
            sup = cv2.dilate(prev, kern)
            un = cv2.morphologyEx(cv2.bitwise_and(cur, cv2.bitwise_not(sup)), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            if un.any():
                tot += float((un > 0).sum()) * px * px
                dt = cv2.distanceTransform(np.where(cv2.bitwise_and(cur, sup) > 0, 0, 255).astype(np.uint8), cv2.DIST_L2, 5) * px
                n, lab, st, cen = cv2.connectedComponentsWithStats(un, 8)
                for k in range(1, n):
                    x, y, w, h, a = st[k]
                    sub = lab[y:y + h, x:x + w] == k
                    rc = float(dt[y:y + h, x:x + w][sub].max())
                    if rc > 1.2 and a * px * px > 0.6:
                        out.append((rc, float(z), float(cen[k][0] * px + off[0]), float(cen[k][1] * px + off[1]), a * px * px))
        prev = cur
    out.sort(reverse=True)
    return area0, tot, out


def thickness(m, n=60000, seed=3):
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    t = S.to_t(m)
    n = int(np.clip(t.area * 2.5, 15000, n))
    pts, fi = trimesh.sample.sample_surface(t, n, seed=seed)
    nr = t.face_normals[fi]
    ray = RayMeshIntersector(t)
    o = pts - nr * 2e-3
    loc, ir, it = ray.intersects_location(o, -nr, multiple_hits=False)
    d = np.full(len(pts), np.inf)
    par = np.zeros(len(pts), bool)
    d[ir] = np.linalg.norm(loc - o[ir], axis=1)
    par[ir] = np.einsum("ij,ij->i", nr[ir], t.face_normals[it]) < -0.85
    return pts, d, par


def cluster(p, r=3.0):
    out = []
    left = np.ones(len(p), bool)
    while left.any():
        i = int(np.argmax(left))
        s = left & (np.linalg.norm(p - p[i], axis=1) < r)
        out.append((int(s.sum()), p[s].mean(0)))
        left &= ~s
    out.sort(key=lambda t: -t[0])
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or list(ORIENT)
    for k in names:
        m, mat = A.part(k)
        lim = 0.75 if mat == "tpu" else 1.05
        pts, d, par = thickness(m)
        thin = par & (d < lim)
        cl = [(n, np.round(c, 1).tolist(), round(float(d[thin][np.linalg.norm(pts[thin] - c, axis=1) < 3.0].min()), 2)) for n, c in cluster(pts[thin])[:5] if n >= 3] if thin.any() else []
        up, why, sup = ORIENT[k]
        b, R = to_bed(m, up)
        a0, tot, ov = overhang(b)
        bb = b.bounding_box()
        # ayni yeri tekrarlama
        sh = []
        for o in ov:
            if any(abs(o[2] - q[2]) < 5 and abs(o[3] - q[3]) < 5 and abs(o[1] - q[1]) < 4 for q in sh):
                continue
            sh.append(o)
        worst = [(round(o[0], 1), "z%.0f" % o[1], np.round(np.array([o[2], o[3], 0]) , 0)[:2].astype(int).tolist(), round(o[4])) for o in sh if o[0] > 2.4][:5]
        ok = "TAMAM" if not worst else ("DESTEK" if sup else "BAK")
        print(f"{k:16s} {mat:10s} govde {len(m.decompose())} ince(<{lim}) {int(thin.sum()):4d} {cl[:3]} | taban {a0:6.0f} mm2 h {bb[5]:5.1f} {ok} {('destek: ' + sup) if sup else ''} {worst}", flush=True)
