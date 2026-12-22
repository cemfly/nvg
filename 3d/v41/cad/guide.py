"""Kilavuz egri: 16 mm'lik yassi seridin alin plakasindan arka module giderken kendi dogal yolu (kafa yuzeyinde jeodezik).
Yassi serit kendi duzleminde bukulemez; yatay gotururseniz kirisir. Kanal, bant yariklari, klipsler ve modulun
kablo girisi bu egriyi izler. Baslangic: cekirdegin ortasi, yatay (tam 45 derece kat)."""
import math
import numpy as np
import head as HD
import p41 as P

Z0, D_REF = P.GUIDE_Z0, 5.0
XC = -121.0
_c = {}


def _f(p):
    return float(HD.head(np.array([p[0]]), np.array([p[1]]), np.array([p[2]]), face=False)[0])


def normal(p, e=0.5):
    n = np.array([_f(p + np.eye(3)[i] * e) - _f(p - np.eye(3)[i] * e) for i in range(3)])
    return n / np.linalg.norm(n)


def _proj(p, d):
    for _ in range(4):
        p = p - (_f(p) - d) * normal(p)
    return p


def curve():
    """-> dict: p (N,3), t, n, w (yukari), th (derece), s"""
    if "g" in _c:
        return _c["g"]
    p = _proj(np.array([HD.surf_x(0, Z0, D_REF), 0.0, Z0]), D_REF)
    n = normal(p)
    t0 = np.array([0, math.cos(math.radians(P.GUIDE_A0)), math.sin(math.radians(P.GUIDE_A0))])
    t = t0 - (t0 @ n) * n
    t /= np.linalg.norm(t)
    P_, T_, N_ = [p], [t], [n]
    for _ in range(260):
        q = _proj(p + t * 1.0, D_REF)
        n = normal(q)
        t = t - (t @ n) * n
        t /= np.linalg.norm(t)
        p = q
        P_.append(p)
        T_.append(t)
        N_.append(n)
    P_, T_, N_ = map(np.array, (P_, T_, N_))
    W = np.cross(N_, T_)
    W *= np.sign(W[:, 2])[:, None]
    th = np.degrees(np.arctan2(P_[:, 1], P_[:, 0] - XC))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P_, axis=0), axis=1))]
    _c["g"] = {"p": P_, "t": T_, "n": N_, "w": W, "th": th, "s": s}
    return _c["g"]


def z_th(th):
    g = curve()
    return np.interp(np.abs(np.asarray(th, float)), g["th"], g["p"][:, 2]).astype(np.float32)


def z_y(y):
    """kanal bolgesi (y < ~70) icin z(y)."""
    g = curve()
    k = g["th"] < 60
    return np.interp(np.clip(np.asarray(y, float), 0, None), g["p"][k, 1], g["p"][k, 2]).astype(np.float32)


def slope_th(th):
    """egrinin yatayla acisi (radyan, asagi inis negatif)."""
    g = curve()
    return np.interp(np.asarray(th, float), g["th"], np.arcsin(np.clip(g["t"][:, 2], -1, 1)))


def at(th):
    g = curve()
    f = lambda a: np.array([np.interp(th, g["th"], a[:, i]) for i in range(3)])
    return f(g["p"]), f(g["t"]), f(g["n"]), f(g["w"])


if __name__ == "__main__":
    for a in (0, 20, 34, 45, 50, 62, 80, 100, 120, 130):
        p, t, n, w = at(a)
        print(a, "p", p.round(1), "egim", round(math.degrees(float(slope_th(a))), 1))


def offset(q, d, step=1):
    """kilavuzun enine q kadar yukarisinda (bant icin +9), kafadan d uzakta egri. -> p, t, th, s"""
    k = ("o", round(q, 2), round(d, 2), step)
    if k not in _c:
        g = curve()
        p = np.array([_proj(g["p"][i] + q * g["w"][i], d) for i in range(0, len(g["p"]), step)])
        t = np.gradient(p, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        th = np.degrees(np.arctan2(p[:, 1], p[:, 0] - XC))
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        _c[k] = (p, t, th, s)
    return _c[k]


def leave(q, d, end_u, end_w):
    """egrinin kafadan teget ayrilip modulun sol kenar cizgisine (bolme u, w; Y serbest) vardigi yer.
    -> (indeks, Y_modul, uc nokta)"""
    import rear as RR
    import p41 as P
    p, t, th, s = offset(q, d)
    X = -(end_u * P.RM_C + end_w * P.RM_S)
    Z = -end_u * P.RM_S + end_w * P.RM_C
    E0, E1 = RR.to_world([X, 0, Z])[0], RR.to_world([X, 1, Z])[0]
    e = E1 - E0
    prev = None
    for i in range(60, len(p)):
        if t[i, 1] > -0.05:
            continue
        lam = (E0[1] - p[i, 1]) / t[i, 1]
        Y = (p[i, 2] + lam * t[i, 2] - E0[2]) / e[2]
        F = p[i, 0] + lam * t[i, 0] - E0[0] - Y * e[0]
        if prev is not None and prev[0] * F <= 0 and lam > 0:
            return i, float(Y), E0 + Y * e
        prev = (F, i)
    raise ValueError("teget bulunamadi")
