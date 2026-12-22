"""v3'te kullanilan kafa modeli (ayni formul), v4.1 dunya cercevesinde. Negatif = kafanin ici.
Kafa v4'e gore 5 mm one gelir (goz mesafesi 27 -> 22 mm)."""
import numpy as np
import p41 as P

OFF = np.array([-5.0 + P.HEAD_DX, 3.0, 0.0])        # v3 -> v4.1
AX_Y, V3_IPD = -35.0, 64.0
YC = AX_Y + V3_IPD / 2
HC, HR, HN = (-126.0, YC, 28.0), (99.0, 77.0, 113.0), 2.5
BAND_C = np.array([-131.0 + P.HEAD_DX, 0.0])        # bant elipsi merkezi


def _L(*c):
    return np.sqrt(sum(ci * ci for ci in c))


def _smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - h) + a * h - k * h * (1 - h)


def _smax(a, b, k):
    return -_smin(-a, -b, k)


def _sphere(x, y, z, c, r):
    return _L(x - c[0], y - c[1], z - c[2]) - r


def _ell(x, y, z, c, rad):
    px, py, pz = (x - c[0]) / rad[0], (y - c[1]) / rad[1], (z - c[2]) / rad[2]
    k0 = _L(px, py, pz)
    k1 = _L(px / rad[0], py / rad[1], pz / rad[2])
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def _F(x, y, z):
    X, Y, Z = np.abs((x - HC[0]) / HR[0]), np.abs((y - HC[1]) / HR[1]), (z - HC[2]) / HR[2]
    rxy = (X ** HN + Y ** HN) ** (1.0 / HN)
    return np.sqrt(rxy * rxy + Z * Z) - 1.0


def cranium(x, y, z, e=0.5):
    F = _F(x, y, z)
    g = _L(_F(x + e, y, z) - _F(x - e, y, z), _F(x, y + e, z) - _F(x, y - e, z), _F(x, y, z + e) - _F(x, y, z - e))
    return F * (2 * e) / np.maximum(g, 1e-9)


def _caps(x, y, z, a, b, r):
    a, b = np.array(a, float), np.array(b, float)
    ba = b - a
    px, py, pz = x - a[0], y - a[1], z - a[2]
    h = np.clip((px * ba[0] + py * ba[1] + pz * ba[2]) / (ba @ ba), 0, 1)
    return _L(px - ba[0] * h, py - ba[1] * h, pz - ba[2] * h) - r


def head(X, Y, Z, face=True):
    """tam kafa (kas, burun, goz cukuru dahil)."""
    x, y, z = X - OFF[0], Y - OFF[1], Z - OFF[2]
    x, y, z = [np.asarray(v, np.float64) for v in (x, y, z)]
    d = cranium(x, y, z)
    d = _smin(d, _ell(x, y, z, (-30, YC, 15), (14, 56, 10)), 9)
    if not face:
        return d
    d = _smin(d, _ell(x, y, z, (-52, YC, -30), (36, 50, 48)), 12)
    for s in (-1, 1):
        d = _smin(d, _ell(x, y, z, (-37, YC + s * 42, -14), (14, 14, 12)), 8)
    for ey in (AX_Y, AX_Y + V3_IPD):
        d = _smax(d, -_sphere(x, y, z, (-25, ey, 2), 13.5), 5)
        d = _smin(d, _sphere(x, y, z, (-34, ey, 0), 12.0), 1.5)
    d = _smin(d, _caps(x, y, z, (-24, YC, -2), (-11, YC, -33), 5.6), 6)
    d = _smin(d, _ell(x, y, z, (-15, YC, -35), (9, 14, 7)), 5)
    d = _smin(d, _ell(x, y, z, (-23, YC, -55), (10, 22, 9)), 7)
    d = _smin(d, _ell(x, y, z, (-42, YC, -76), (26, 38, 24)), 10)
    d = _smin(d, _ell(x, y, z, (-78, YC, -58), (50, 60, 38)), 14)
    d = _smin(d, _caps(x, y, z, (-115, YC, -40), (-120, YC, -220), 50), 22)
    for s in (-1, 1):
        d = _smin(d, _ell(x, y, z, (-122, YC + s * 76, -8), (16, 7, 30)), 4)
    return np.maximum(d, -150.0 - z)


def at(p):
    p = np.atleast_2d(np.asarray(p, float))
    return head(p[:, 0], p[:, 1], p[:, 2])


def surf_x(y, z, d=0.0, front=True):
    """kafanin (ofset d) on / arka yuzunun x'i."""
    lo, hi = (-126.0 + P.HEAD_DX - 5, 40.0) if front else (-126.0, -330.0)
    for _ in range(60):
        m = (lo + hi) / 2
        if at([m, y, z])[0] < d:
            lo = m
        else:
            hi = m
    return (lo + hi) / 2
