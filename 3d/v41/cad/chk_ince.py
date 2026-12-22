"""Bicak sirti kontrolu: baski yonunde dilimlenir; 0.36 mm'den ince (tek cizgiden dar) kalan ve kalin govdeye 0.6 mm'den uzaga uzanan bolgeler."""
import sys
import numpy as np
import cv2
import asm as A
import chk_print as CP
import export as EX

PX = 0.06


def ince(m, up, lay=0.24, lim=0.36, uz=0.6):
    q, _ = CP.to_bed(m, up)
    b = q.bounding_box()
    W, H = int((b[3] - b[0]) / PX) + 40, int((b[4] - b[1]) / PX) + 40
    off = np.array([b[0], b[1]]) - 20 * PX
    k = int(round(lim / PX))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    ku = int(round(uz / PX))
    kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ku + 1, 2 * ku + 1))
    out = []
    for z in np.arange(lay / 2, b[5], lay):
        pl = q.slice(float(z)).to_polygons()
        if not len(pl):
            continue
        im = np.zeros((H, W), np.uint8)
        cv2.fillPoly(im, [np.round((np.asarray(p) - off) / PX).astype(np.int32) for p in pl], 255)
        op = cv2.morphologyEx(im, cv2.MORPH_OPEN, ker)
        th = cv2.bitwise_and(im, cv2.bitwise_not(cv2.dilate(op, kd)))
        n, lb, st, ct = cv2.connectedComponentsWithStats(th)
        for i in range(1, n):
            a = st[i, 4] * PX * PX
            if a > 0.12:
                out.append((a, z, *(ct[i] * PX + off)))
    return out


if __name__ == "__main__":
    pat = sys.argv[1:]
    for name, fn, up, mat, *_ in EX.TABLE + [("kask/" + r[0], *r[1:]) for r in EX.KASK]:
        if pat and not any(p in name for p in pat):
            continue
        r = ince(fn(), up)
        if r:
            r.sort(reverse=True)
            zs = [q[1] for q in r]
            print(f"{name:32s} {len(r):3d} ince bolge, toplam {sum(q[0] for q in r):.1f} mm2, z {min(zs):.1f}..{max(zs):.1f}  en buyuk", [(round(a, 2), round(z, 1), round(x, 1), round(y, 1)) for a, z, x, y in r[:3]], flush=True)
