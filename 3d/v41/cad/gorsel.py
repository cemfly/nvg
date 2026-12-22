"""Gorsel yardimcilar: kafa modeli ve 25 mm tepe kayisi (kumas; basilmaz)."""
import math
import numpy as np
from scipy.spatial import ConvexHull
import p41 as P
import sdfk as S
import head as HD

ST = 1.7                                              # kayis kalinligi


def _sd_path(U, V, pts):
    r = sg = None
    for a, b in zip(pts[:-1], pts[1:]):
        d, _ = S.sd_seg2(U, V, tuple(a), tuple(b))
        cr = (b[0] - a[0]) * (V - a[1]) - (b[1] - a[1]) * (U - a[0])
        q = np.where(cr > 0, d, -d)
        if r is None:
            r, sg = d, q
        else:
            m = d < r
            r, sg = np.where(m, d, r), np.where(m, q, sg)
    return sg


def top_strap(h=0.6):
    """ust baglantinin yarigindan modulun ust ilmegine."""
    import rear as RR
    import bant as BN
    xc, zc = -121.0, 25.0
    p, ss, _, n, _ = BN._top_path()
    i = int(np.argmin(np.abs(ss - BN.TOP_SLOT)))
    st = p[i] + n[i] * 0.2                                # citanin altindan
    # kabuk agzinin altindan girer, cubugun ustunden gecer
    end, *tip = (RR.to_world([0, *p])[0][[0, 2]] for p in ((60.0, -12.4), (55.4, -12.3), (53.2, -6.6), (52.0, -6.1), (49.0, -5.8)))
    a0, a1 = (math.degrees(math.atan2(q[1] - zc, q[0] - xc)) for q in (st, end))
    q = []
    for a in np.arange(a0 + 5, a1, 3.0):
        t = math.radians(a)
        lo, hi = 20.0, 200.0
        for _ in range(45):
            m = (lo + hi) / 2
            if float(HD.head(np.array([xc + m * math.cos(t)]), np.array([0.0]), np.array([zc + m * math.sin(t)]), face=False)[0]) < 1.1:
                lo = m
            else:
                hi = m
        q.append(np.array([xc + lo * math.cos(t), zc + lo * math.sin(t)]))
    pts = np.vstack([[st], q, [end]])
    hv = set(ConvexHull(pts).vertices.tolist()) | {0, len(pts) - 1}       # gergin bantta icbukey kalan nokta olmaz
    pts = np.vstack([pts[sorted(hv)], tip])
    L = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    g = S.Grid((pts[:, 0].min() - 4, -14, pts[:, 1].min() - 4), (pts[:, 0].max() + 4, 14, pts[:, 1].max() + 4), h)
    d = _sd_path(g.X, g.Z, pts)
    d = d * np.sign(float(np.mean(_sd_path(np.array([xc]), np.array([zc + 200.0]), pts))))
    return g.mesh(lambda X, Y, Z: S.shell_max(np.abs(d - ST / 2) - ST / 2, np.abs(Y) - 12.5)), L


def head_mesh(h=2.0):
    g = S.Grid((-235, -92, -150), (10, 92, 150), h)
    return g.mesh(lambda X, Y, Z: HD.head(X, Y, Z), tol=0.05)
