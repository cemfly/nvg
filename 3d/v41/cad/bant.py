"""Kablo bandi (sol): kablo kanali ile kayis tek TPU parca. Oluk ic yuze acik; ic kapak seridi ile kapanir.
+ sag kanat (30 mm lastik kayisin ucu) + ust baglanti (tepe kayisi). Hepsinin cekirdek ucu ayni T'dir (alin.tee).
Duz basilir (gorunen yuz tablada); montaj hali kafa egrisine sarilmis olarak hesaplanir."""
import math
import numpy as np
import manifold3d as mf
from scipy.spatial import cKDTree
import p41 as P
import sdfk as S
import head as HD
import guide as GU
import alin as AL
import rear as RR

DS = 0.5
EDGE_C = 67.6                                       # bandin taban duzlemine dondugu kose (bolme u)
_c = {}


def _unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def _d_in(s):
    """bandin ic yuzunun kafadan uzakligi: yuvada 2.95, sonra kafaya iner."""
    return P.BND_E0 + (0.8 - P.BND_E0) * S.sstep(np.asarray(s, float), 7.0, 36.0)


def _bay_w(u, v, w, side=-1):
    X, Z = u * P.RM_C + w * P.RM_S, -u * P.RM_S + w * P.RM_C
    return RR.to_world([side * X, v, Z])[0]


def _round_corner(p, i, R):
    """cok parcali cizginin i. kosesini R yaricapli yayla yuvarla (3B)."""
    a, b, c = p[i - 1], p[i], p[i + 1]
    u, v = _unit(a - b), _unit(c - b)
    th = math.acos(np.clip(u @ v, -1, 1))
    L = min(R / math.tan(th / 2), 0.9 * min(np.linalg.norm(a - b), np.linalg.norm(c - b)))
    R = L * math.tan(th / 2)
    m = _unit(u + v)
    o = b + m * (R / math.sin(th / 2))
    n0, n1 = b + u * L - o, b + v * L - o
    w = math.acos(np.clip(_unit(n0) @ _unit(n1), -1, 1))
    k = max(int(w * R / 0.5), 3)
    t = np.linspace(0, 1, k)
    arc = [(math.sin((1 - q) * w) * n0 + math.sin(q * w) * n1) / math.sin(w) + o for q in t]
    return np.vstack([p[:i], arc, p[i + 1:]])


def path(side=1):
    """-> dict(p, t, n, w, s): bandin IC YUZ orta cizgisi ve cercevesi. side=-1: sag kanat + kayis (sol cercevede dondurulur)."""
    if side in _c:
        return _c[side]
    g = GU.curve()
    i0 = int(np.argmax(g["p"][:, 1] > AL.S_IN))                    # tam S_IN'de basla (egri 1 mm adimli)
    fr = (AL.S_IN - g["p"][i0 - 1, 1]) / (g["p"][i0, 1] - g["p"][i0 - 1, 1])
    p0 = g["p"][i0 - 1] + fr * (g["p"][i0] - g["p"][i0 - 1])
    s0 = g["s"][i0 - 1] + fr * (g["s"][i0] - g["s"][i0 - 1])
    q = [GU._proj(a, float(_d_in(s - s0))) for a, s in zip(np.vstack([p0[None], g["p"][i0 + 1:]]), np.r_[s0, g["s"][i0 + 1:]])]
    q = np.array(q)
    n = np.array([GU.normal(a) for a in q])
    if side > 0:
        E = (EDGE_C, 0.12)                                       # bant tabanin kenarindan once doner, sonra tabana paralel girer (0.12 mm bosluk)
        end = lambda v, k: _bay_w(EDGE_C - k, v, 0.12)
    else:                                                        # sag kayis: ilmekten gecer (tabanin altindan)
        E = (62.0, -P.RM_FL - 2.9)
        end = lambda v, k: _bay_w(62.0 - k, v, -P.RM_FL - 2.9)
    E0, E1 = _bay_w(E[0], 0, E[1]), _bay_w(E[0], 1, E[1])
    ex = E1 - E0
    t = np.gradient(q, axis=0)
    t = _unit(t)
    prev = None
    for i in range(45, len(q)):
        if t[i, 1] > -0.05:
            continue
        lam = (E0[1] - q[i, 1]) / t[i, 1]
        Y = (q[i, 2] + lam * t[i, 2] - E0[2]) / ex[2]
        F = q[i, 0] + lam * t[i, 0] - E0[0] - Y * ex[0]
        if prev is not None and prev[0] * F <= 0 and lam > 0:
            break
        prev = (F, i)
    Pe = E0 + Y * ex
    # modul icinde: tabanin ust yuzunde, seridin yonunde ilerler
    tail = end(float(Y), 22.0)
    pts = np.vstack([q[:i + 1], [Pe], [tail]])
    pts = _round_corner(pts, len(pts) - 2, 8.0 if side > 0 else 4.0)
    # esit aralikla yeniden ornekle
    ss = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    sn = np.arange(0, ss[-1], DS)
    p = np.c_[[np.interp(sn, ss, pts[:, k]) for k in range(3)]].T
    ker = np.ones(9) / 9
    ps = np.c_[[np.convolve(np.pad(p[:, k], 4, mode="edge"), ker, "valid") for k in range(3)]].T
    ps[:5], ps[-5:] = p[:5], p[-5:]
    p = ps
    t = _unit(np.gradient(p, axis=0))
    # normal: kafada yuzey normali, modulde taban normali; aradakiler yumusak
    nh = np.array([GU.normal(a) for a in p])
    nb = _bay_w(0, 0, 1.0) - _bay_w(0, 0, 0.0)
    sl = ss[i]                                                    # kafadan ayrildigi yer
    se = float(np.interp(0, [0, 1], [0, 1])) + np.linalg.norm(np.diff(pts[: i + 2], axis=0), axis=1).sum() - 6.0
    k = S.sstep(sn, sl, max(se, sl + 5)).astype(float)[:, None]
    nn = nh * (1 - k) + nb * k
    nn = nn - (nn * t).sum(1, keepdims=True) * t
    nn = _unit(nn)
    w = np.cross(nn, t)
    w *= np.sign(w[:, 2])[:, None]
    B0, B1 = _bay_w(RR.EDGE_U, float(Y), 0.0), _bay_w(RR.EDGE_U - 1, float(Y), 0.0)
    i_e = int(np.argmin(np.abs((p - B0) @ (B1 - B0)) + (sn < sl) * 99))
    _c[side] = {"edge": float(sn[i_e]), "p": p, "t": t, "n": nn, "w": w, "s": sn, "Y": float(Y), "leave": sl, "end": float(np.linalg.norm(np.diff(pts[: i + 2], axis=0), axis=1).sum()), "tree": cKDTree(p)}
    return _c[side]


def co(X, Y, Z, side=1):
    """dunya -> bant koordinatlari (s, q, e). side=-1 icin once aynalanir."""
    c = path(side)
    X, Y, Z = np.broadcast_arrays(X, Y, Z)
    q = np.c_[X.ravel(), (Y.ravel() if side > 0 else -Y.ravel()), Z.ravel()].astype(np.float32)
    _, i = c["tree"].query(q, workers=2)
    d = q - c["p"][i]
    s = c["s"][i] + (d * c["t"][i]).sum(1)
    e = (d * c["n"][i]).sum(1)
    w = (d * c["w"][i]).sum(1)
    return [a.reshape(X.shape).astype(np.float32) for a in (s, w, e)]


def boxes(side, s0, s1, step=400.0):
    """yolu izleyen izgara kutulari (uzun parca istenirse bolunur)."""
    c = path(side)
    out = []
    a = s0
    while a < s1:
        b = min(a + step, s1)
        m = (c["s"] >= a - 3) & (c["s"] <= b + 3)
        q = c["p"][m]
        pad = [8, 8, 17.5] if abs(side) == 1 else [8, 17.5, 8]
        lo, hi = q.min(0) - pad, q.max(0) + pad
        out.append((a, b, lo, hi))
        a = b
    return out


def wrap(fn, side, s0, s1, h=0.45):
    """fn(s, q, e) SDF'ini yola sar."""
    ms = []
    for a, b, lo, hi in boxes(side, s0, s1):
        if side < 0:
            lo, hi = np.array([lo[0], -hi[1], lo[2]]), np.array([hi[0], -lo[1], hi[2]])
        g = S.Grid(lo, hi, h)
        s, q, e = co(g.X, g.Y, g.Z, side)
        far = np.sqrt(np.maximum(np.abs(q) - 17, 0) ** 2 + np.maximum(np.abs(e - 2.5) - 6, 0) ** 2)
        m = g.mesh(lambda X, Y, Z: S.shell_max(fn(s, q, e), far - 0.5, a - s, s - b - 0.02))
        ms.append(m)
    return mf.Manifold.batch_boolean(ms, mf.OpType.Add)


# ------------------------------------------------------------------ KABLO BANDI
def lens():
    """bandin boylari: dis yuzun bittigi yer (taban kenari), pimin yeri, ayaklarin sonu."""
    c = path(1)
    se = c["edge"]                                  # taban kenari (u = 62.6)
    sp = se + (RR.EDGE_U - RR.POST_U)
    return se, sp, sp + 3.6


HOLE_P = 7.0                                        # ayar delikleri arasi
CV_END = 0.35                                       # ic kapak tabanin kenarina bu kadar kala biter: arada serit gorunmez


def _pos(s, q, e, side=1):
    """yuva bolgesinde (s < 20) serit koordinati -> dunya (Y, Z)."""
    c = path(side)
    k = int(22 / DS)
    a = np.clip(np.asarray(s, float), 0, 20)
    f = lambda A_, i: np.interp(a, c["s"][:k], A_[:k, i]).astype(np.float32)
    r = (np.asarray(s) - a).astype(np.float32)
    Y = f(c["p"], 1) + f(c["n"], 1) * e + f(c["w"], 1) * q + f(c["t"], 1) * r
    Z = f(c["p"], 2) + f(c["n"], 2) * e + f(c["w"], 2) * q + f(c["t"], 2) * r
    return Y, Z


def warp(m, side):
    """DUZ (baski) parcayi yola sar: x = s, y = q, z = BND_T - e. side: 1 kablo bandi, -1 sag kanat, 2 kask, ("ust" / "alt") orta duzlem."""
    if side in ("ust", "alt"):
        p2, ss, t2, n2, _ = _mid_path(side == "ust")
        o = np.zeros(len(p2))
        p, t, n, w = np.c_[p2[:, 0], o, p2[:, 1]], np.c_[t2[:, 0], o, t2[:, 1]], np.c_[n2[:, 0], o, n2[:, 1]], np.c_[o, o + 1, o]
    else:
        c = path(side)
        ss, p, t, n, w = c["s"], c["p"], c["t"], c["n"], c["w"]

    def f(v):
        s, q, e = v[:, 0], v[:, 1], P.BND_T - v[:, 2]
        a = np.clip(s, ss[0], ss[-1])
        k = lambda A_: np.stack([np.interp(a, ss, A_[:, i]) for i in range(3)], 1)
        r = k(p) + k(t) * (s - a)[:, None] + k(n) * e[:, None] + k(w) * q[:, None]
        if side == -1:
            r[:, 1] *= -1
        return r
    r = m.refine_to_length(1.5).warp_batch(f)
    if r.volume() < 0:                                               # el yonu ters dondu (parca q'ya gore simetrik): ucgenleri cevir
        o_ = r.to_mesh()
        r = mf.Manifold(mf.Mesh(vert_properties=np.array(o_.vert_properties, np.float32, order="C"), tri_verts=np.array(np.asarray(o_.tri_verts)[:, ::-1], np.uint32, order="C")))
    return r


def tee_pockets(h=0.3):
    """cekirdekten cikarilan dort cep: sol, sag, ust, alt. Duz cercevede kesin cisim olarak kurulur, yola sarilir, cercevede kirpilir."""
    g = S.Grid((-4.0, -16.0, -1.5), (17.0, 16.0, 7.5), h)
    P3 = [g.mesh(lambda X, Y, Z, i=i: AL.pocket(X, Y, P.BND_T - Z)[i]) for i in range(3)]
    q = S.Grid((-70, -48, 28), (10, 48, 80), 0.3)
    in0 = q.mesh(lambda X, Y, Z: S.hmax(AL.outline(Y, Z) + P.CO_WR))
    in1 = q.mesh(lambda X, Y, Z: S.hmax(AL.outline(Y, Z) + P.CO_WR - 0.45))
    clip = lambda k: (warp(P3[0], k) ^ in0) + warp(P3[1], k) + (warp(P3[2], k) ^ in1)
    l = clip(1)
    b = [warp(g.mesh(lambda X, Y, Z, i=i: AL.pocket(X, Y, P.BND_T - Z, AL.sp(X, P.BND_T - Z) - P.TE_L - 0.3)[i]), "alt") for i in range(3)]
    return [l, S.mirror_y(l), clip("ust"), b[0] + b[1] + b[2]]


def band_sdf(s, q, e, trimmed=True):
    se, sp, sx = lens()
    x1 = sx if trimmed else sp + HOLE_P + 3.6
    a0, a1, ap = P.BND_EAR
    kulak = np.where(q < 0, ap * S.sstep(s, a0 - 14.0, a0 + 6.0) * (1 - S.sstep(s, a1 - 6.0, a1 + 14.0)), 0.0).astype(np.float32)      # kulak kepcesinin ustunde alt kenar yumusakca yukselir
    f = AL.with_tee(s, q, e, S.smax(AL._body(s, q, e, P.BND_W - kulak, s1=se + 40), s - x1, 2.0))
    cut = [AL.groove(s, q, e, -5.0, se - 1.5)]
    # modulde iki ayak: dis yuz tabanin kenarinda biter, serit arasindan yukselir
    cut.append(S.smax((se - 2.0) - s, np.abs(q) - P.BND_GW, 3.0))
    # agizdaki donuste yan raylar kertikli: bant burada yalniz dis yuzunden bukulur
    for k in range(6):
        cut.append(S.hmax(np.abs(s - (se - 2.6 - 2.9 * k)) - 0.75, e - 3.75, np.abs(q) - 13.9))          # yan kenar kapali: disaridan gorunmez
    for k in (-1, 0, 1):
        cut.append(S.hmax(np.sqrt((s - sp - k * HOLE_P) ** 2 + (np.abs(q) - RR.LEG_Q) ** 2) - (RR.POST_R + 0.12 + np.maximum(1.15 - e, 0)), e - RR.POST_H - 0.2))      # kor delik: disaridan gorunmez; agzi pimin konik dibine gore pahli
    return S.hmax(f, -e, e - P.BND_T, S.neg(S.hmin(*cut)))


def band():
    """takili hal: basilan duz parcanin (fazla delik boyu kesilmis) yola sarilmis bicimi."""
    return S.biggest(warp(flat(band_sdf, -2.5, lens()[2] + 0.5), 1))[0]


def cover_sdf(s, q, e, s0=1.4):
    """ic kapak seridi: oluga yandan tirnakla oturur."""
    se, _, _ = lens()
    w = np.abs(q) - AL.lip_w(e) + 0.13
    f = S.hmax(w, np.abs(e - 0.5) - 0.42, s0 - s, s - (se - CV_END))
    k = S.hmax(w, 8.15 - np.abs(q), np.abs(e - 0.95) - 0.43, s0 - s, s - (se - CV_END))
    return S.hmin(f, k)


def cover():
    return S.biggest(warp(cover_flat(), 1))[0]


# ------------------------------------------------------------------ SAG KANAT
WING_L, SLOT_S = 47.0, 40.2


def wing_sdf(s, q, e):
    f = AL.with_tee(s, q, e, AL._body(s, q, e, P.BND_W + 3.0 * S.sstep(s, 24.0, 38.0), s1=WING_L))
    cut = S.hmin(S.hmax(np.abs(q) - 9.0, e - 3.5, -5.0 - s, s - 31.0),                      # ici bos: hafif ve esnek
                 S.smax(np.abs(s - SLOT_S) - 1.9, np.abs(q) - 15.4, 1.5),
                 S.hmax(SLOT_S - s, np.abs(q) - 15.4, e - 2.05))                            # kayis uctaki citanin altindan girip yariktan disari doner
    return S.hmax(f, -e, e - P.BND_T, S.neg(cut))


def wing():
    return S.biggest(warp(wing_flat(), -1))[0]


# ------------------------------------------------------------------ UST BAGLANTI (25 mm tepe kayisi)
TOP_L, TOP_SLOT = 24.0, 17.6


def _mid_path(up=True):
    """orta duzlemde (y = 0) kafa boyunca yukari (tepe) ya da asagi (kask kancasi) giden yol."""
    if ("mid", up) not in _c:
        z0, sg = (AL.Z_TOP, 1) if up else (AL.Z_BOT, -1)
        z = np.arange(z0 - sg * 8, z0 + sg * 40, sg * 0.25)
        dd = lambda s: P.BND_E0 + ((1.0 - P.BND_E0) * float(S.sstep(s, 6.0, 18.0)) if up else 0.0)
        p, s = [], -8.0
        x0 = None
        for zz in z:
            x = HD.surf_x(0, zz, dd(s))
            if x0 is not None:
                s += math.hypot(x - x0[0], zz - x0[1])
            x0 = (x, zz)
            p.append((x, zz))
        p = np.array(p)
        ss = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        ss -= np.interp(z0 * sg, z * sg, ss)
        t = _unit(np.gradient(p, axis=0))
        n = np.c_[t[:, 1], -t[:, 0]]
        n = n * np.sign(n[:, :1])                                     # disari (+x)
        _c[("mid", up)] = (p, ss, t, n, cKDTree(p))
    return _c[("mid", up)]


def _top_path():
    return _mid_path(True)


def top_sdf(s, q, e):
    f = AL.with_tee(s, q, e, AL._body(s, q, e, 16.6, s1=TOP_L))
    cut = S.hmin(S.hmax(np.abs(q) - 9.0, e - 3.5, -5.0 - s, s - 9.0), S.smax(np.abs(s - TOP_SLOT) - 1.8, np.abs(q) - 13.2, 1.5),
                 S.hmax(TOP_SLOT - s, np.abs(q) - 13.2, e - 2.05))
    return S.hmax(f, -e, e - P.BND_T, S.neg(cut))


def top_conn():
    return S.biggest(warp(top_flat(), "ust"))[0]


# ------------------------------------------------------------------ YUVA TAPASI: bos kalan yuvayi kapatir (kafada alt yuva, kaskta yan kayis yoksa iki yan yuva)
PLUG_U = P.TE_L + P.CO_WR + 0.1                      # dis ucu cercevenin dis yuzuyle bir


def plug_sdf(s, q, e):
    u = AL.sp(s, e)
    b = S.shell_max(np.abs(q) - P.NE_HW, 1.0 - u, 0.6 - e, e - P.BND_T)
    return S.hmin(AL.tee(s, q, e), S.smax(b, u - PLUG_U, 1.0))


def socket_plug():
    return S.biggest(warp(plug_flat(), "alt"))[0]


# ------------------------------------------------------------------ BASKI HALI (duz): x boyca, y enine, z: dis yuz tablada
def flat(fn, s0, s1, h=0.25, qmax=19.0):
    """gorunen (dis) yuz z=0'da olacak bicimde duz hali."""
    ms = []
    a = s0
    while a < s1:
        b = min(a + 400.0, s1)
        g = S.Grid((a - 0.5, -qmax, -0.6), (b + 0.5, qmax, P.BND_T + 0.6), h)
        m = g.mesh(lambda X, Y, Z: S.hmax(fn(X, Y, P.BND_T - Z), a - X, X - b - 0.01))
        ms.append(m)
        a = b
    m = mf.Manifold.batch_boolean(ms, mf.OpType.Add)
    m, _ = S.biggest(m)
    return m


def band_flat(h=0.25):
    return flat(lambda s, q, e: band_sdf(s, q, e, trimmed=False), -2.5, lens()[1] + HOLE_P + 5.0, h)


def cover_flat(h=0.2):
    return flat(cover_sdf, 0.0, lens()[0], h)


def wing_flat(h=0.25):
    return flat(wing_sdf, -2.5, WING_L + 0.5, h)


def top_flat(h=0.25):
    return flat(top_sdf, -2.5, TOP_L + 0.5, h)


def plug_flat(h=0.2):
    return flat(plug_sdf, -2.5, 12.0, h)


# ------------------------------------------------------------------ gorsel: sag lastik kayis
def strap_right(h=0.5):
    """30 mm lastik kayis: sag kanadin yarigindan modulun sag ilmegine (tek kat)."""
    c = path(-1)
    s1 = c["s"][-1] - 13.0                              # ilmegin cubugunu doner, ustune katlanir (tek kat cizilir)
    f = lambda s, q, e: S.shell_max(np.abs(q) - 15.0, np.abs(e - 1.0) - 0.85, SLOT_S - 0.6 - s, s - s1)
    return wrap(f, -1, SLOT_S, s1, h)


FLAT = {"kablo_bandi_duz": (band_flat, "tpu"), "bant_ic_kapak_duz": (cover_flat, "tpu"), "sag_kanat_duz": (wing_flat, "tpu"), "ust_baglanti_duz": (top_flat, "tpu"), "yuva_tapa_duz": (plug_flat, "tpu")}      # baski hali
PARTS = {"kablo_bandi": (band, "tpu"), "bant_ic_kapak": (cover, "tpu"), "sag_kanat": (wing, "tpu"), "ust_baglanti": (top_conn, "tpu"), "yuva_tapa": (socket_plug, "tpu")}

if __name__ == "__main__":
    import time
    a, b = path(1), path(-1)
    print("module varis Y: sol", round(a["Y"], 1), " sag", round(b["Y"], 1), " bant boyu", [round(v, 1) for v in lens()], " kafadan ayrilma s", round(a["leave"], 1))
    ang = math.degrees(math.acos(np.clip(a["t"][int(a["leave"] / DS) + 6] @ a["t"][-2], -1, 1)))
    print("agizda donus", round(ang, 1), "derece")
    for k, (f, mat) in PARTS.items():
        t = time.time()
        m = f()
        print(f"{k:14s} {m.volume()/1000:6.2f} cm3 {m.volume()*P.TPU_RHO:5.1f} g govde {len(m.decompose())} {[round(v,1) for v in m.bounding_box()]} {time.time()-t:.1f}s", flush=True)
