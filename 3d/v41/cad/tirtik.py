"""Kare tirtik: silindir yuzeyine izgara duzeninde kucuk kesik piramitler (tepesi duz kare). Ortak dil: tac, topuz, on halka, goz halkasi."""
import numpy as np
import manifold3d as mf

_c = {}


def pads(R, depth, xs, n, wu, wx, fl=0.35, phase=0.0, R_row=None):
    """x eksenli silindir. R: taban yaricapi, depth: yukseklik, xs: sira merkezleri, n: cevredeki kare sayisi,
    wu/wx: tepe olculeri (cevre / eksen boyunca), fl: yan yuzlerin yatikligi. R_row: siraya gore taban yaricapi."""
    out = []
    for i, x in enumerate(xs):
        r = R if R_row is None else R_row[i]
        a = np.array([[sx * (wx / 2 + fl), su * (wu / 2 + fl), rr] for sx in (-1, 1) for su in (-1, 1) for rr in (r - 0.5, r)])
        b = np.array([[sx * wx / 2, su * wu / 2, r + depth] for sx in (-1, 1) for su in (-1, 1)])
        p = mf.Manifold.hull_points(np.vstack([a, b]).astype(np.float64)).translate([x, 0, 0])
        out += [p.rotate([360.0 * k / n + phase, 0, 0]) for k in range(n)]
    return mf.Manifold.batch_boolean(out, mf.OpType.Add)


def count(R, pitch, even=2):
    n = int(round(2 * np.pi * R / pitch))
    return n - n % even
