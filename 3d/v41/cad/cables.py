"""Kablo yollari (dunya cercevesi, inik konum): iki kamera seridi ve tel demeti. Boylar burada hesaplanir.
Yol: tup tepsisi -> boyun -> kopru yatagi -> catal tepsisi -> mafsalin ustu -> cekirdegin ust centigi -> cekirdegin ici
(45 derece kat) -> kablo bandinin ic olugu -> modulun sol agzi -> Ethernet jakinin ustu (45 derece kat) -> Pi soketi."""
import math
import numpy as np
import p41 as P
import sdfk as S
import head as HD
import mount as M
import rear as RR
import guide as GU
import alin as AL
import bant as BN


def bay_pt(u, v, w, s=-1):
    X, Z = u * P.RM_C + w * P.RM_S, -u * P.RM_S + w * P.RM_C
    return RR.to_world([s * X, v, Z])[0]


def plen(p):
    return float(np.linalg.norm(np.diff(np.asarray(p, float), axis=0), axis=1).sum())


def bend_save(p, r=3.0):
    """kosegenlerin r yaricapli yayla donulmesinin kazandirdigi boy (45 derece yassi katlar haric)."""
    p = np.asarray(p, float)
    d = np.diff(p, axis=0)
    L = np.linalg.norm(d, axis=1)
    d = d[L > 0.05] / L[L > 0.05][:, None]
    a = np.arccos(np.clip(np.sum(d[:-1] * d[1:], axis=1), -1, 1))
    return float(sum(2 * r * math.tan(x / 2) - r * x for x in a if x > 0.35 and x < 2.6))


def _tube(p, side, ipd=64.0):
    """tup yereli -> dunya (sol yerel ic yan = -y)."""
    d = math.radians(P.ipd_to_delta(ipd))
    x, y, z = p
    y = y + P.IPD_NOM / 2 - P.HY
    z = z - P.HZ
    c, s = math.cos(d), math.sin(d)
    y, z = c * y - s * z + P.HY, s * y + c * z + P.HZ
    return np.array([x, side * y, z])


# Istif: teller seritlerin ALTINDAN gelir (ekran fisi seridin altindadir) ve koprude, catalda altta kalir. Mafsal ilmegini
# donunce sira kendiliginden ters doner: cekirdekte ve bantta seritler kafaya yakin, teller dista. Modulun icinde teller
# seritlerin UST kenarindan dolanip altlarina girer ve Ethernet ile sogutucunun arasindan GPIO'ya gider.
WT_T, WT = 0.85, 1.75                                  # tel katmani: tupte 8 tel tek sira, koprudan sonra 22 tel iki sira
FOLD_TX = (P.FOLD_X0 + P.FOLD_X1) / 2                 # tupteki katlama merkezi x
FOLD_BX = (P.CAB_X0 + P.CAB_X1) / 2                   # koprudeki katlama merkezi x
KT = 0.36                                              # yassi katta seridin kendi ustune binen katinin yuksekligi (serit kalinligi + pay)
D_FFC = 4.89                                           # cekirdekte ilk (sag) seridin kafadan uzakligi; katlanan ucu KT kadar kafaya yakin (ped 4.35'te biter)
BOY = 500.0                                            # hazir seridin boyu
E_FFC = 1.2                                            # kablo bandinda ilk seridin ic yuzden yuksekligi (ic kapak 0.9'da biter)


def fork_pt(e1, e2):
    return np.array([P.PL[0] + e1 * P.FORK_E1[0] + e2 * P.FORK_E2[0], 0.0, P.PL[1] + e1 * P.FORK_E1[1] + e2 * P.FORK_E2[1]])


def _loop_line(o0, o1, n=24):
    """TPU dilin ic yaninda (mafsala bakan yuz), dil orta cizgisinden o0..o1 mm iceride giden cizgi."""
    ln = M.flap_line(n)
    t = np.gradient(ln, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    nr = np.c_[t[:, 1], -t[:, 0]]
    c = np.array(P.PU)
    k = len(ln) // 2
    if np.linalg.norm(ln[k] + nr[k] - c) > np.linalg.norm(ln[k] - c):
        nr = -nr
    q = ln + nr * np.linspace(o0, o1, len(ln))[:, None]
    return [np.array([x, 0.0, z]) for x, z in q]


def core_pt(y, d):
    """cekirdegin icinde, kilavuz uzerinde nokta."""
    g = GU.curve()
    i = int(np.argmin(np.abs(g["p"][:, 1] - y) + (g["th"] > 60) * 99))
    return GU._proj(g["p"][i], d)


def wf_in(side, layer=None):
    """modulde Ethernet jakinin ustunde gelen katin yuksekligi (bolme w): sag serit altta, iki kati ust uste, sonra sol."""
    layer = (0 if side > 0 else 1) if layer is None else layer
    return P.PI_SO + 1.6 + 13.8 + 0.7 + 2 * KT * (1 - layer)


R_IN = 3.0                                             # sokete inis yayi


def ilmek_yolu(side, artan):
    """modulde seridin fazlasi: Pi'nin HDMI kenari ustunde yatik S. -> [(v, w)], ucu, yaricap
    Serit soketin ustunden gecip v = vt'ye gider, asagi doner, geri gelip sokete iner. Net donus ayni kaldigi icin kontaklarin baktigi yan degismez.
    Ust serit (sol) dis ilmektir ve yakin sokete, alt serit (sag) ic ilmektir ve uzak sokete iner: kesismezler."""
    t0 = P.PI_SO + 1.6
    wg = wf_in(side)
    wf = wg + KT
    vs = P.PI_VT - (48.8 if side > 0 else 55.0)
    wl = 12.1 if side > 0 else 13.2
    r = (wf - wl) / 2
    v0 = P.RM_YC
    d3 = [np.array([0, a, b]) for a, b in ((v0, wg), (vs - 2.6, wg), (vs, wg - 3.0), (vs, t0 + 1.5))]
    L0 = plen(d3) - bend_save(d3)
    sabit = math.pi * r + math.pi / 2 * R_IN + (wl - R_IN - t0 - 1.5) - 2 * r - v0 - vs - R_IN
    vt = (L0 + artan - sabit) / 2
    q = [(v0, wf), (vt - r, wf)]
    q += [(vt - r + r * math.sin(a), wf - r + r * math.cos(a)) for a in np.linspace(0, math.pi, 13)[1:-1]]
    q += [(vt - r, wl), (vs + R_IN, wl)]
    q += [(vs + R_IN - R_IN * math.sin(a), wl - R_IN + R_IN * math.cos(a)) for a in np.linspace(0, math.pi / 2, 7)[1:-1]]
    q += [(vs, wl - R_IN), (vs, t0 + 1.5)]
    return q, vt, r


def ilmek_noktalari(side, artan, pt=bay_pt):
    uf = P.PI_U0 + 56 - 8.5
    return [pt(uf, v, w) for v, w in ilmek_yolu(side, artan)[0]]


def boy(side, ipd=64.0):
    sg = ffc(side, ipd)
    return sum(plen(p) for _, p in sg) - sum(bend_save(p) for _, p in sg)


def modul_seridi(p5, q, vy, xw):
    """modul icindeki serit: kata kadar 16 mm, ilmek 16 mm, son 9 mm (22 pin mini uc) 11.6 mm."""
    a = ribbon(p5, vy, FFC_W, FFC_T)
    q = [np.asarray(x, float) for x in q]
    u = q[-1] + (q[-2] - q[-1]) / np.linalg.norm(q[-2] - q[-1]) * 6.5
    return a + ribbon(q[:-1] + [u], xw, FFC_W, FFC_T) + ribbon([u, q[-1]], xw, 11.6, FFC_T)


def ffc(side, ipd=64.0, layer=None):
    """kamera seridi orta cizgisi: kose noktalari ve bolum adlari. layer: koprude alttaki 0 (sol), ustteki 1 (sag)."""
    layer = (0 if side > 0 else 1) if layer is None else layer
    seg = []
    t = lambda *p: _tube(p, side, ipd)
    ly, lo = 0.35 * layer, 0.35 * (1 - layer)              # ilmekten sonra sira ters: sag serit icte
    zt = P.TRAY_Z + 0.35 + WT_T
    a = [t(P.X_HQB - 1.3, 0, 13.3 - 3.5), t(P.X_HQB - 1.3, 0, zt), t(FOLD_TX, 0, zt)]
    seg.append(("tup: soket -> tepsi katlamasi", a))
    # tepside ic kenara, boynun icinden yukari, kopru yatagina
    zw = P.CAB_Z0 + 0.4 + WT_T
    zb = P.CAB_Z0 + 0.35 + WT + 0.2 + 1.10 * layer          # ortada teller iki sira: seritler esikten sonra yukselir; sag serit, sol seridin iki katinin ustunden gecer
    b = [t(FOLD_TX, 0, zt + KT), t(FOLD_TX, -8.7, zt + KT), t(FOLD_TX, -10.4, zt + 3.4), np.array([FOLD_BX, side * 21.4, 28.2]),
         np.array([FOLD_BX, side * 21.2, zw - 0.3]), np.array([FOLD_BX, side * 19.4, zw + 0.25]), np.array([FOLD_BX, side * 11.0, zb]), np.array([FOLD_BX, 0.0, zb])]
    seg.append(("tup -> kopru ortasi", b))
    # kopru icinde arkaya, catal tepsisine (tellerin ustunde)
    e = fork_pt
    c = [b[-1] + np.array([0, 0, KT]), np.array([28.3, 0, 33.95 + 0.77 * layer]), np.array([27.0, 0, 34.17 + 0.43 * layer]), np.array([18.5, 0, 33.74 + WT + ly]), np.array([15.3, 0, 39.3 + ly]), e(9.0, -0.28 + ly), e(13.0, -2.35 + WT + ly), e(26.4, -2.3 + WT + ly)]
    seg.append(("kopru -> catal", c))
    # mafsal ilmegi: dil disarida, seritler onun hemen altinda, teller en icte (mafsala yakin)
    e2 = -2.3 + WT + ly
    d = [c[-1]] + _loop_line(M.LID_TOP - M.FLAP_T / 2 - e2, 0.75 + lo)[1:] + [core_pt(0.0, D_FFC + 2 * KT * (1 - layer))]
    seg.append(("mafsal ilmegi -> cekirdekteki kat", d))
    # cekirdegin icinde, kilavuz boyunca sola
    do = D_FFC + 2 * KT * (1 - layer) - KT                  # kat calisana (kafa tarafina) dogru: cikan uc icte
    f = [core_pt(y, do + (P.BND_E0 + E_FFC + lo - do) * float(S.sstep(y, 14.0, AL.S_IN - 3.0))) for y in np.linspace(0, AL.S_IN - 1.5, 14)]
    seg.append(("cekirdek ici", f))
    # kablo bandinin olugunda
    c1 = BN.path(1)
    k1 = c1["s"] <= c1["edge"]
    g = [f[-1]] + list((c1["p"] + c1["n"] * (E_FFC + lo))[k1][4::3])
    seg.append(("kablo bandi", g))
    # modul ici: duvar boyunca yukari, Ethernet jakinin ustunde katlama, soketlere Ethernet yanindan inis.
    # (kablonun iki ucunda temas ayni yuzde; 4 kattan sonra temaslar Ethernet'e bakar: Pi 5'in istedigi yon)
    uf = P.PI_U0 + 56 - 8.5
    t0 = P.PI_SO + 1.6
    wf = wf_in(side, layer)
    bxs = 55.0 if side < 0 else 48.8                      # alttaki (sag) serit yakin sokete, ustteki (sol) uzaktakine: kesismezler
    vs = P.PI_VT - bxs
    du = 0.42 * (1 - layer)                               # dik cikista alt alta degil yan yana dururlar
    h = [g[-1], bay_pt(60.6, P.RM_YC, 0.5 + lo), bay_pt(54.0 + du, P.RM_YC, wf - 1.0), bay_pt(52.3 + du, P.RM_YC, wf), bay_pt(uf, P.RM_YC, wf), bay_pt(uf, vs - 2.6, wf), bay_pt(uf, vs, wf - 3.0),
         bay_pt(uf, vs, t0 + 1.5)]
    seg.append(("modul ici -> Pi soketi", h))
    return seg


FFC_W, FFC_T = 16.0, 0.35
WIRE_W, WIRE_T = 11.5, 1.75                          # 22 tel 30 AWG (0.8 mm) iki sira + kilif


def _wdir(name, side, ipd, p):
    if name.startswith("tup: soket"):
        d = math.radians(P.ipd_to_delta(ipd)) * side
        return np.array([0, math.cos(d), math.sin(d)])
    if name.startswith("tup -> kopru"):
        return np.array([1.0, 0, 0])
    if name.startswith("kopru ->") or name.startswith("mafsal"):
        return np.array([0, 1.0, 0])
    if name.startswith("cekirdek"):
        g = GU.curve()                                     # serit kilavuz boyunca duz: enine yon kilavuzun w'si
        return g["w"][int(np.argmin(np.linalg.norm(g["p"] - p, axis=1)))]
    if name.startswith("kablo bandi"):
        c = BN.path(1)
        return c["w"][int(c["tree"].query(p)[1])]
    return None


def ribbon(pts, wd, w, t, lift=0.0):
    """noktalar boyunca serit: ardisik kesitlerin disbukey zarfi. lift: kalinlik yonunde kaydirma."""
    import manifold3d as mf
    pts = [np.asarray(p, float) for p in pts]
    pts = [pts[0]] + [b for a, b in zip(pts[:-1], pts[1:]) if np.linalg.norm(b - a) > 0.05]
    dirs = [(b - a) / np.linalg.norm(b - a) for a, b in zip(pts[:-1], pts[1:])]
    out = None
    for i, d in enumerate(dirs):
        c = []
        for p in (pts[i], pts[i + 1]):
            W = wd[i] if isinstance(wd, list) else wd
            N = np.cross(d, W)
            N /= np.linalg.norm(N)
            for a in (-1, 1):
                for b in (-1, 1):
                    c.append(p + a * w / 2 * W + (b * t / 2 + lift) * N)
        h = mf.Manifold.hull_points(np.array(c, np.float64))
        out = h if out is None else out + h
    return out


def solids(ipd=64.0, moving=None):
    """[(ad, kati)] iki kamera seridi. moving='on': yalniz catalla birlikte kalkan bolum; 'sabit': plakadan sonrasi."""
    o = []
    for side, nm in ((1, "L"), (-1, "R")):
        for k, (name, pts) in enumerate(ffc(side, ipd)):
            if name.startswith("modul"):
                xw = bay_pt(10, 0, 0) - bay_pt(0, 0, 0)
                m = modul_seridi(pts[:5], ilmek_noktalari(side, BOY - boy(side, ipd)), RR.to_world([0, 1, 0])[0] - RR.to_world([0, 0, 0])[0], xw / np.linalg.norm(xw))
            else:
                wd = [_wdir(name, side, ipd, (np.asarray(p) + np.asarray(q)) / 2) for p, q in zip(pts[:-1], pts[1:]) if np.linalg.norm(np.asarray(q) - np.asarray(p)) > 0.05]
                m = ribbon(pts, wd, FFC_W, FFC_T)
            o.append((f"ffc_{nm}_{k}", m))
    return o


def wire_paths(ipd=64.0):
    """[(ad, noktalar, enine yon(ler), en, kalinlik)] teller: her tupten 8, koprude birlesip 22; Pi'nin GPIO basligina kadar."""
    o = []
    Y = np.array([0, 1.0, 0])
    for side, nm in ((1, "L"), (-1, "R")):
        t = lambda *p: _tube(p, side, ipd)
        z0 = P.TRAY_Z + WT_T / 2 + 0.05
        zb = P.CAB_Z0 + WT_T / 2 + 0.05
        a = [t(46.2, 0, 15.9), t(46.2, 0, z0), t(FOLD_TX, 0, z0)]
        d = math.radians(P.ipd_to_delta(ipd)) * side
        o.append((f"tel_{nm}_0", a, np.array([0, math.cos(d), math.sin(d)]), 6.6, WT_T))
        b = [a[-1], t(FOLD_TX, -8.9, z0), t(FOLD_TX, -10.9, z0 + 3.6), np.array([FOLD_BX, side * 20.7, 28.0]), np.array([FOLD_BX, side * 20.5, zb]), np.array([FOLD_BX, side * 5.0, zb])]
        o.append((f"tel_{nm}_1", b, np.array([1.0, 0, 0]), 6.6, WT_T))
    e, h = fork_pt, WT / 2
    c = [np.array([FOLD_BX - 1, 0, P.CAB_Z0 + h + 0.05]), np.array([27.0, 0, 32.2 + h]), np.array([18.5, 0, 33.4 + h + 0.1]), np.array([14.2, 0, 38.6]), e(9.0, -1.55), e(13.0, -2.55 + h + 0.02), e(26.4, -2.55 + h + 0.02)]
    o.append(("tel_2", c, Y, WIRE_W, WT))
    off = 0.75 + 0.35 + 0.2 + h                            # dil + iki serit + bosluk
    dw = D_FFC + 2 * KT + 0.19 + h                        # cekirdekte: seritlerin onunde (katta iki serit dort kat olur)
    q = [c[-1]] + _loop_line(M.LID_TOP - M.FLAP_T / 2 + 2.5 - h - 0.05, off)[1:] + [core_pt(0.0, dw)]
    o.append(("tel_3", q, Y, WIRE_W, WT))
    de = P.BND_E0 + E_FFC + 0.35 + 0.22 + h                # yuvada: bandin olugundaki derinlik
    q = [core_pt(y, dw + (de - dw) * float(S.sstep(y, 14.0, AL.S_IN - 3.0))) for y in np.linspace(0, AL.S_IN - 1.5, 14)]
    o.append(("tel_4", q, [_wdir("cekirdek", 1, ipd, (a + b) / 2) for a, b in zip(q[:-1], q[1:])], WIRE_W, WT))
    c1 = BN.path(1)
    k1 = c1["s"] <= c1["edge"] - 1.0
    q = [q[-1]] + list((c1["p"] + c1["n"] * (E_FFC + 0.35 + 0.22 + h))[k1][4::3])
    o.append(("tel_5", q, [_wdir("kablo bandi", 1, ipd, (a + b) / 2) for a, b in zip(q[:-1], q[1:])], WIRE_W, WT))
    # modulde: seritlerin ust kenarindan (v = -12) dolanip altlarina girer, Ethernet ile sogutucu arasindaki 5.5 mm'den GPIO'ya
    vy = RR.to_world([0, 1, 0])[0] - RR.to_world([0, 0, 0])[0]
    o.append(("tel_6", [o[-1][1][-1], bay_pt(62.2, P.RM_YC + 2.0, 3.0), bay_pt(60.6, -13.6, 5.9)], vy, 8.0, WT))
    o.append(("tel_7", [bay_pt(60.9, -13.6, 5.6), bay_pt(59.4, -9.3, 8.0), bay_pt(56.6, -9.9, 8.8), bay_pt(53.0, -14.5 + P.PI_DV, 9.6), bay_pt(46.0, -16.75 + P.PI_DV, 10.2), bay_pt(6.0, -16.75 + P.PI_DV, 10.6), bay_pt(3.6, -15.9 + P.PI_DV, 15.6)], vy, 5.0, 3.6))
    return o


def wire_solids(ipd=64.0):
    return [(n, ribbon(p, wd, w, t)) for n, p, wd, w, t in wire_paths(ipd)]


def report(ipd=64.0):
    out = {}
    for side, nm in ((1, "sol"), (-1, "sag")):
        sg = ffc(side, ipd)
        out[nm] = [(k, plen(p)) for k, p in sg]
    return out


if __name__ == "__main__":
    for ipd in (58, 64, 70):
        r = report(ipd)
        for nm in r:
            tot = sum(v for _, v in r[nm]) - sum(bend_save(q) for _, q in ffc(1 if nm == 'sol' else -1, ipd))
            print(ipd, nm, "toplam %.0f mm" % tot, "" if ipd != 64 else " | ".join(f"{k} {v:.0f}" for k, v in r[nm]))
