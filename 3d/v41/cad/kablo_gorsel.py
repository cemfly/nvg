"""Kablolarin gorsel hali: cables.py'deki ayni yollar, ama bukumler yayli ve dort yassi kat gercekteki gibi 45 derece kosegenli.
(Boy ve cakisma hesabi cables.py'den yapilir; bu dosya yalniz gorseller ve 3B goruntuleyici icindir.)"""
import math
import numpy as np
import manifold3d as mf
import p41 as P
import sdfk as S
import cables as CB
import rear as RR
import kask as KK

u_ = lambda a: a / np.linalg.norm(a)


def yuvarla(pts, r=3.2, k=6):
    """cok parcali cizginin koselerini r yaricapli yayla yuvarla (sigmazsa kucult)."""
    p = [np.asarray(pts[0], float)] + [np.asarray(b, float) for a, b in zip(pts[:-1], pts[1:]) if np.linalg.norm(np.asarray(b, float) - np.asarray(a, float)) > 0.05]
    out = [p[0]]
    for i in range(1, len(p) - 1):
        a, b, c = p[i - 1], p[i], p[i + 1]
        u, v = u_(a - b), u_(c - b)
        th = math.acos(float(np.clip(u @ v, -1, 1)))
        if math.pi - th < math.radians(9):
            out.append(b)
            continue
        L = min(r / math.tan(th / 2), 0.48 * np.linalg.norm(a - b), 0.48 * np.linalg.norm(c - b))
        R = L * math.tan(th / 2)
        o = b + u_(u + v) * (R / math.sin(th / 2))
        n0, n1 = b + u * L - o, b + v * L - o
        w = math.pi - th
        for q in np.linspace(0, 1, k):
            out.append((math.sin((1 - q) * w) * n0 + math.sin(q * w) * n1) / math.sin(w) + o)
    out.append(p[-1])
    return out


def kat(c, a, b, n):
    """45 derece yassi kat: gelen yon a, giden yon b (birim, dik), duzlem normali n -> kesilecek dis kose."""
    m, e = u_(a - b), u_(a + b)
    q = [c + m * x + e * y + n * z for x in (0.0, 13.0) for y in (-13.0, 13.0) for z in (-1.6, 1.6)]
    return mf.Manifold.hull_points(np.array(q, float))


def _katla(parts, wdir):
    """parts [(ad, noktalar)] -> [kati]: koseler yayli, dik donuslerde 45 derece yassi kat. wdir(ad, orta) -> enine yon."""
    w = CB.FFC_W / 2
    out, fold = [], {}                                     # fold: i. parcanin sonunda kat var mi
    for i in range(len(parts) - 1):
        a, b = parts[i][1], parts[i + 1][1]
        da, db = u_(a[-1] - a[-2]), u_(b[1] - b[0])
        if abs(float(da @ db)) < 0.25 and np.linalg.norm(a[-1] - b[0]) < 0.6:
            fold[i] = (b[0], da, u_(db - (db @ da) * da))
    for i, (name, pts) in enumerate(parts):
        if i in fold:
            pts = pts[:-1] + [pts[-1] + fold[i][1] * w]
        if i - 1 in fold:
            pts = [pts[0] - fold[i - 1][2] * w] + pts[1:]
        q = yuvarla(pts)
        m = CB.ribbon(q, [wdir(name, (x + y) / 2) for x, y in zip(q[:-1], q[1:])], CB.FFC_W, CB.FFC_T)
        if name == "modul b":
            m = m ^ _ince(q, wdir(name, None))
        for j in (i, i - 1):
            if j in fold:
                c, a, b = fold[j]
                n = u_(np.cross(a, b))
                m = m - kat(c, a, b, n)
                if j == i:                                     # katin sirti: iki kati birlestiren ince yuvarlak
                    h = float((parts[i + 1][1][0] - parts[i][1][-1]) @ n)
                    e = u_(a + b) * (w * math.sqrt(2) - 0.05)
                    k0 = c - n * h / 2                         # c = giden katin baslangici
                    m = m + S.m_cyl(k0 - e, k0 + e, (abs(h) + CB.FFC_T) / 2, n=20)
        out.append(m)
    return out


def serit(side, ipd=64.0):
    vy = RR.to_world([0, 1, 0])[0] - RR.to_world([0, 0, 0])[0]
    xw = u_(CB.bay_pt(10, 0, 0) - CB.bay_pt(0, 0, 0))
    parts = []
    for name, pts in CB.ffc(side, ipd):
        pts = [np.asarray(p, float) for p in pts]
        # kat merkezi pts[4]; artan boy (serit 500 mm) Pi'nin ustunde yatik S ilmekle toplanir (cables.ilmek_yolu)
        parts += [("modul a", pts[:5]), ("modul b", CB.ilmek_noktalari(side, CB.BOY - CB.boy(side, ipd)))] if name.startswith("modul") else [(name, pts)]
    return _katla(parts, lambda n, c: vy if n == "modul a" else xw if n == "modul b" else CB._wdir(n, side, ipd, c))


def serit_kask(side, ipd=64.0):
    Y = np.array([0, 1.0, 0])
    vy = u_(KK.module_pose()[:, :3] @ Y)
    xw = u_(KK._bay(10, 0, 0) - KK._bay(0, 0, 0))
    parts, on = [], [n for n, _ in KK.ffc(side, ipd)[:2]]
    for name, pts in KK.ffc(side, ipd):
        pts = [np.asarray(p, float) for p in pts]
        parts += [("modul a", pts[:5]), ("modul b", CB.ilmek_noktalari(side, CB.BOY - KK.cable_len(side, ipd)[0], KK._bay))] if name.startswith("modul") else [(name, pts)]
    return _katla(parts, lambda n, c: vy if n == "modul a" else xw if n == "modul b" else CB._wdir(n, side, ipd, c) if n in on else Y)


def _ince(q, xw):
    """Pi ucunda serit 11.6 mm'ye daralir (22 pin mini uc)."""
    n = len(q)
    s = np.r_[0, np.cumsum([np.linalg.norm(b - a) for a, b in zip(q[:-1], q[1:])])]
    r = None
    for i in range(n - 1):
        ww = [11.6 if s[-1] - s[j] < 9.0 else min(16.2, 11.6 + (s[-1] - s[j] - 9.0) * 1.2) for j in (i, i + 1)]
        c = [p + sg * x / 2 * xw + d for p, x in ((q[i], ww[0]), (q[i + 1], ww[1])) for sg in (-1, 1) for d in np.eye(3)[:0].tolist() or [np.zeros(3)]]
        d = u_(np.cross(q[i + 1] - q[i], xw))
        h = mf.Manifold.hull_points(np.array([v + d * z for v in c for z in (-3, 3)], float))
        r = h if r is None else r + h
    return r


def _tel(L):
    out = []
    for n, p, wd, w, t in L:
        q = yuvarla(p, 2.6)
        W = wd
        if isinstance(wd, list):
            mid0 = [(np.asarray(a, float) + np.asarray(b, float)) / 2 for a, b in zip(p[:-1], p[1:])]
            W = [wd[int(np.argmin([np.linalg.norm((a + b) / 2 - x) for x in mid0[: len(wd)]]))] for a, b in zip(q[:-1], q[1:])]
        out.append((n, CB.ribbon(q, W, w, t)))
    return out


def hepsi(ipd=64.0, kask=False):
    """[(kati, malzeme, ad)]"""
    o = []
    for s, nm in ((1, "L"), (-1, "R")):
        o += [(m, "ffc", f"ffc_{nm}_{i}") for i, m in enumerate((serit_kask if kask else serit)(s, ipd))]
    L = [x for x in CB.wire_paths(ipd) if x[0].startswith(("tel_L", "tel_R"))] + KK.wire_paths(ipd) if kask else CB.wire_paths(ipd)
    return o + [(m, "wire", n) for n, m in _tel(L)]
