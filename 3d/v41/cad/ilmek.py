"""Kaldirma sirasinda mafsal ilmegi: kamera seritleri ve TPU kapak dili sabit boylu esnek serit (elastika) olarak cozulur.
Uclar: catalda (catalla doner), cekirdegin centiginde (sabit). Cikti: her aci icin en kucuk bukulme yaricapi ve parcalara en yakin yer."""
import math
import sys
import numpy as np
from scipy.optimize import minimize
import p41 as P
import mount as M
import head as HD
import guide as GU
import cables as CB


def rot(p, a, c):
    t = math.radians(a)
    q = np.asarray(p, float) - c
    return np.array([q[0] * math.cos(t) - q[1] * math.sin(t), q[0] * math.sin(t) + q[1] * math.cos(t)]) + c


def elastika(p0, a0, p1, a1, L, n=40):
    """p0'dan a0 (radyan) yonunde cikip p1'e a1 yonunde varan, L boyundaki en az egilme enerjili egri -> (noktalar, en kucuk yaricap)"""
    ds = L / n
    d = np.asarray(p1, float) - p0
    best = None
    for kv in (-1, 0, 1):                                  # farkli sarma sayilari
        b1 = a1 + 2 * math.pi * kv
        if abs(b1 - a0) > 1.6 * math.pi:
            continue
        for bump in (-1.2, -0.4, 0.4, 1.2):
            s = (np.arange(n) + 0.5) / n
            x0 = a0 + (b1 - a0) * s + bump * np.sin(math.pi * s)
            E = lambda t: float(((t[0] - a0) * 2) ** 2 + ((b1 - t[-1]) * 2) ** 2 + (np.diff(t) ** 2).sum())

            def dE(t):
                g = np.zeros(n)
                q = np.diff(t)
                g[:-1] -= 2 * q
                g[1:] += 2 * q
                g[0] += 8 * (t[0] - a0)
                g[-1] -= 8 * (b1 - t[-1])
                return g
            con = [{"type": "eq", "fun": lambda t: np.array([np.cos(t).sum() * ds - d[0], np.sin(t).sum() * ds - d[1]]),
                    "jac": lambda t: np.vstack([-np.sin(t) * ds, np.cos(t) * ds])}]
            r = minimize(E, x0, jac=dE, constraints=con, method="SLSQP", options={"maxiter": 300, "ftol": 1e-9})
            if r.success and np.abs(con[0]["fun"](r.x)).max() < 1e-3 and (best is None or r.fun < best[0]):
                best = (r.fun, r.x)
    if best is None:
        return None, 0.0
    t = best[1]
    p = np.vstack([p0, p0 + np.cumsum(np.c_[np.cos(t), np.sin(t)] * ds, axis=0)])
    k = np.abs(np.diff(np.r_[a0, t, t[-1]])) / ds
    return p, float(1 / max(k[1:-1].max(), 1e-6))


def uclar(kask=False):
    """-> geo, (serit baslangici, yonu, boyu), (dil baslangici, yonu, boyu), centik noktasi, centik yonu"""
    if kask:
        import kask as KK
        g = KK.geo()
        N, N2 = KK.xz(60.5, 5.6), KK.xz(56.5, 5.4)
        Nf, Nf2 = KK.xz(61.0, 6.6), KK.xz(57.0, 5.6)
        seg = dict(CB_seg(KK.ffc(1)))
        p_s = np.array([seg["mafsal ilmegi"][0][0], seg["mafsal ilmegi"][0][2]])
        L_s = CB.plen(seg["mafsal ilmegi"]) + 0.0
        N, N2 = np.array([seg["mafsal ilmegi"][-1][0], seg["mafsal ilmegi"][-1][2]]), KK.xz(52.0, 5.55)
    else:
        g = M.HEAD_G
        N, N2 = np.array([HD.surf_x(0, 60.0, 5.0), 60.0]), np.array([HD.surf_x(0, 56.0, 4.9), 56.0])
        Nf, Nf2 = np.array([HD.surf_x(0, 61.0, 5.7), 61.0]), np.array([HD.surf_x(0, 57.2, 5.0), 57.2])
        seg = dict(CB_seg(CB.ffc(1)))
        q = np.array(seg["mafsal ilmegi -> cekirdekteki kat"])
        p_s = q[0][[0, 2]]
        k = int(np.argmax((q[:, 2] < 60.0) & (np.arange(len(q)) > len(q) // 2)))
        L_s = CB.plen(q[:k + 1]) + 0.0
        N = q[k][[0, 2]]
        N2 = np.array([HD.surf_x(0, N[1] - 4, 4.9), N[1] - 4])
    ln = M.flap_line(60, g)
    j = int(np.argmin(np.linalg.norm(ln - Nf, axis=1)))
    L_f = M.poly_len(ln[:j + 1])
    a = math.atan2(g.E1[1], g.E1[0])
    w = lambda u, v: math.atan2(v[1] - u[1], v[0] - u[0])
    return g, (p_s, a, L_s), (ln[0], a, L_f), (N, w(N, N2)), (Nf, w(Nf, Nf2))


def CB_seg(sg):
    return [(n, [np.asarray(x, float) for x in p]) for n, p in sg]


def egri(lift, kask=False, ne="serit"):
    g, s, f, n, nf = uclar(kask)
    U = np.array(g.PU)
    p, a, L = s if ne == "serit" else f
    e = n if ne == "serit" else nf
    return elastika(rot(p, lift, U), a + math.radians(lift), e[0], e[1], L)


if __name__ == "__main__":
    for kask in (False, True):
        for ne in ("serit", "dil"):
            o = []
            for t in range(0, 121, 15):
                p, r = egri(t, kask, ne)
                o.append(f"{t}:{r:.1f}" if p is not None else f"{t}:COZUM YOK")
            print(("kask " if kask else "kafa ") + ne, "aci:en kucuk yaricap mm ->", "  ".join(o), flush=True)
