"""Takma yolu kontrolu: her parca, montaj sirasindaki haliyle kendi yolunda kaydirilir; engellere batma derinligi olculur.
Yontem: engeller vokselle (0.3 mm) doldurulur, ic mesafe donusumu alinir; hareketli parcanin yuzey noktalari sorgulanir."""
import math
import sys
import numpy as np
import numba as nb
from scipy.ndimage import distance_transform_edt
import p41 as P
import sdfk as S
import asm as A
import komp as K

HV = 0.3


@nb.njit(cache=True)
def _fill(v, f, lo, h, nx, ny, nz):
    occ = np.zeros((nx, ny, nz), np.bool_)
    cnt = np.zeros((nx, ny), np.int32)
    M = 96
    hit = np.zeros((nx, ny, M), np.float32)
    for t in range(f.shape[0]):
        a, b, c = v[f[t, 0]], v[f[t, 1]], v[f[t, 2]]
        x0 = min(a[0], b[0], c[0]); x1 = max(a[0], b[0], c[0])
        y0 = min(a[1], b[1], c[1]); y1 = max(a[1], b[1], c[1])
        i0 = max(0, int(math.ceil((x0 - lo[0]) / h))); i1 = min(nx - 1, int(math.floor((x1 - lo[0]) / h)))
        j0 = max(0, int(math.ceil((y0 - lo[1]) / h))); j1 = min(ny - 1, int(math.floor((y1 - lo[1]) / h)))
        d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(d) < 1e-12:
            continue
        for i in range(i0, i1 + 1):
            x = lo[0] + i * h
            for j in range(j0, j1 + 1):
                y = lo[1] + j * h
                u = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / d
                w = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / d
                if u >= 0 and w >= 0 and u + w < 1:
                    z = a[2] + u * (b[2] - a[2]) + w * (c[2] - a[2])
                    k = cnt[i, j]
                    if k < M:
                        hit[i, j, k] = z
                        cnt[i, j] = k + 1
    for i in range(nx):
        for j in range(ny):
            n = cnt[i, j]
            if n < 2:
                continue
            q = np.sort(hit[i, j, :n])
            # esit gecisleri (kenar ikizleri) ele
            k = 0
            while k + 1 < n:
                za, zb = q[k], q[k + 1]
                if zb - za < 1e-5:
                    k += 2
                    continue
                r0 = max(0, int(math.ceil((za - lo[2]) / h))); r1 = min(nz - 1, int(math.floor((zb - lo[2]) / h)))
                for r in range(r0, r1 + 1):
                    occ[i, j, r] = True
                k += 2
    return occ


def vox(ms, lo, hi):
    n = np.ceil((np.array(hi) - lo) / HV).astype(int) + 1
    occ = np.zeros(tuple(n), bool)
    jit = np.array([0.0131, 0.0173, 0.0])
    for m in ms:
        o = m.to_mesh()
        v = np.asarray(o.vert_properties)[:, :3].astype(np.float64) + jit
        f = np.asarray(o.tri_verts).astype(np.int64)
        b0, b1 = v.min(0), v.max(0)
        if np.any(b0 > hi) or np.any(b1 < lo):
            continue
        occ |= _fill(v, f, np.array(lo, float), HV, *n)
    return occ


def sample(m, dens=5.0, cap=90000):
    t = S.to_t(m)
    n = int(min(cap, max(4000, t.area * dens)))
    import trimesh
    p, _ = trimesh.sample.sample_surface(t, n, seed=1)
    return np.vstack([p, t.vertices[:: max(1, len(t.vertices) // 20000)]])


VLIM = 0.30                                                # sert parcalar: yolun hicbir adiminda bundan cok kesisme (mm3) olamaz


def tam_hacim(moving, obstacles, poses, prof):
    """voksel taramasi degen adimlarda gercek kesisim hacmi. Son konumdaki (bilerek) siki gecme cikarilir. -> (en buyuk, adim, kutu)"""
    ob = [(o, np.array(o.bounding_box()[:3]), np.array(o.bounding_box()[3:])) for o in obstacles]

    def v(T):
        s, bx = 0.0, None
        for m in moving:
            q = m.transform(np.asarray(T)[:3])
            b = q.bounding_box()
            for o, l, h in ob:
                if any(b[i] > h[i] or l[i] > b[i + 3] for i in range(3)):
                    continue
                k = q ^ o
                w = k.volume()
                if w > 0.01:
                    s += w
                    if bx is None or w > bx[0]:
                        bx = (w, [round(x, 1) for x in k.bounding_box()])
        return s, bx
    son = v(poses[-1])[0]
    best = (0.0, None, None)
    ad = [i for i in range(len(poses) - 1) if prof[i] > 0]
    ad = ad if len(ad) <= 40 else [ad[int(round(j))] for j in np.linspace(0, len(ad) - 1, 40)]
    for i in ad:
        w, bx = v(poses[i])
        if w - son > best[0]:
            best = (w - son, i, bx)
    return best


def path(name, moving, obstacles, poses, tol, verbose=True):
    """moving: [Manifold]; poses: [4x4]; donus: en buyuk batma ve yeri."""
    pts = np.vstack([sample(m) for m in moving])
    ext = []
    for T in poses:
        q = pts @ T[:3, :3].T + T[:3, 3]
        ext.append((q.min(0), q.max(0)))
    lo0, hi0 = np.min([e[0] for e in ext], 0) - 2, np.max([e[1] for e in ext], 0) + 2
    obb = [(np.array(o.bounding_box()[:3]), np.array(o.bounding_box()[3:])) for o in obstacles]
    lo = np.maximum(lo0, np.min([b[0] for b in obb], 0) - 2)
    hi = np.minimum(hi0, np.max([b[1] for b in obb], 0) + 2)
    occ = vox(obstacles, lo, hi)
    dep = distance_transform_edt(occ, sampling=HV).astype(np.float32)
    n = np.array(occ.shape)
    worst, wi, wp = 0.0, None, None
    prof = []
    for i, T in enumerate(poses):
        q = pts @ T[:3, :3].T + T[:3, 3]
        k = np.rint((q - lo) / HV).astype(int)
        ok = np.all((k >= 0) & (k < n), axis=1)
        d = np.zeros(len(q), np.float32)
        d[ok] = dep[k[ok, 0], k[ok, 1], k[ok, 2]]
        j = int(np.argmax(d))
        prof.append(float(d[j]))
        if d[j] > worst:
            worst, wi, wp = float(d[j]), i, q[j]
    good = worst <= tol
    if verbose:
        ek = ""
        if tol <= 0.5:                                     # sert parca: vokselin toleransi yetmez, gercek hacimle dogrula
            h, hi_, hb = tam_hacim(moving, obstacles, poses, prof)
            good = good and h <= VLIM
            ek = f"  hacim {h:.2f} mm3" + (f" adim {hi_}/{len(poses)-1} {hb}" if h > 0.05 else "")
        print(f"{'TAMAM' if good else 'TAKILIYOR':9s} {name:46s} batma {worst:4.2f} (sinir {tol})" + ek + ("" if good else f"  adim {wi}/{len(poses)-1} yer {None if wp is None else np.round(wp,1)}  son poz {prof[-1]:.2f}"))
    return good, worst, wi, wp, prof


def sonuc(ad, r, h, lim):
    """en iyi yol secilen parcalar: sonuc satiri (gercek hacim olcutuyle)."""
    good = h[0] <= lim
    print(f"{'TAMAM' if good else 'TAKILIYOR':9s} {ad:62s} batma {r[1]:.2f}  hacim {h[0]:.2f} mm3 (sinir {lim})" + (f" adim {h[1]} {h[2]}" if h[0] > 0.05 else ""), flush=True)
    return good


def Tr(v):
    T = np.eye(4)
    T[:3, 3] = v
    return T


def Ry(deg, p):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    T = np.eye(4)
    T[:3, :3] = R
    p = np.array(p, float)
    T[:3, 3] = p - R @ p
    return T


def Rx(deg, p):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    T = np.eye(4)
    T[:3, :3] = R
    p = np.array(p, float)
    T[:3, 3] = p - R @ p
    return T


def line(v, L, n=None, step=1.0):
    """v yonunden (uzaktan) gelip yerine oturan dogrusal yol."""
    v = np.array(v, float) / np.linalg.norm(v)
    n = n or int(L / step)
    return [Tr(v * L * (1 - i / n)) for i in range(n + 1)]


def tube_checks():
    p = lambda k: A.part(k)[0]
    tp = {k: m for k, m, _ in K.tube_parts()}
    sc = {k: (h + b, d, pos, dr) for k, (h, b), d, pos, dr in K.tube_screws()}
    ok = []
    R = lambda *a, **k: ok.append(path(*a, **k)[0])
    R("kamera + lens -> orta govde (arkadan)", [tp["kamera"], tp["lens"]], [p("orta")], line((-1, 0, 0), 60), 0.45)
    m2 = [sc[f"M2x4_ekran{i}"][0] for i in range(4)]
    R("ekran + tasiyici (M2'ler takili) -> arkadan", [p("tasiyici"), tp["ekran"], tp["ekran_fisi"]] + m2, [p("orta"), tp["kamera"], tp["lens"]], line((-1, 0, 0), 50), 0.45)
    base = [p("orta"), tp["kamera"], tp["lens"], p("tasiyici"), tp["ekran"]] + m2
    for i in range(4):
        m, d, pos, dr = sc[f"M2.5x16_yigin{i}"]
        drv = S.m_cyl(np.array(pos) - np.array(d) * 1.7, np.array(pos) - np.array(d) * 70, dr / 2)
        cl = S.m_cyl(np.array(pos), np.array(pos) + np.array(d) * 17.5, 1.6)
        R(f"M2.5x16 no{i} + tornavida (arkadan)", [m, drv], [q for q in base if q is not base[0]] + [p("orta") - cl], line(-np.array(d), 30), 0.45)
    R("ara halka -> kovan (onden)", [p("ara_halka")], [p("kovan")], line((1, 0, 0), 60), 0.45)
    R("goz mercegi -> kovan (onden)", [tp["goz_mercegi"]], [p("kovan"), p("ara_halka")], line((1, 0, 0), 60), 0.45)
    R("mercek halkasi -> kovan (onden)", [p("mercek_halka")], [p("kovan"), tp["goz_mercegi"]], line((1, 0, 0), 60), 0.45)
    all_in = base + [sc[f"M2.5x16_yigin{i}"][0] for i in range(4)]
    z0 = -1.25
    pos = [Tr((-60 + 60 * i / 60, 0, z0)) for i in range(61)] + [Tr((0, 0, z0 * (1 - i / 8))) for i in range(9)]
    R("kovan (mercekli) -> orta govde: sur + yukari bas", [p("kovan"), p("ara_halka"), p("mercek_halka"), tp["goz_mercegi"]], all_in, pos, 0.45)
    for i in range(2):
        m, d, ps, dr = sc[f"M3x6h_cene{i}"]
        drv = S.m_cyl(np.array(ps) - np.array(d) * 0.2, np.array(ps) - np.array(d) * 70, dr / 2)
        cl = S.m_cyl(np.array(ps) - np.array(d) * 1, np.array(ps) + np.array(d) * 7, 1.9)
        R(f"M3x6 havsa no{i} + tornavida (alttan)", [m, drv], [p("orta") - cl, p("kovan")], line(-np.array(d), 20), 0.45)
    tw = P.BAYO_TW
    pos = [Rx(-tw, (0, 0, 0)) @ Tr((45 * (1 - i / 45), 0, 0)) for i in range(46)] + [Rx(-tw * (1 - i / 12), (0, 0, 0)) for i in range(13)]
    g1 = path("siperlik: it + cevir", [p("siperlik")], all_in + [p("kovan")], pos, 0.45, verbose=False)
    pos2 = [Rx(tw, (0, 0, 0)) @ Tr((45 * (1 - i / 45), 0, 0)) for i in range(46)] + [Rx(tw * (1 - i / 12), (0, 0, 0)) for i in range(13)]
    g2 = path("siperlik: it + cevir (ters yon)", [p("siperlik")], all_in + [p("kovan")], pos2, 0.45, verbose=False)
    g = min((g1, "-", pos), (g2, "+", pos2), key=lambda t: t[0][1])
    h = tam_hacim([p("siperlik")], all_in + [p("kovan")], g[2], g[0][4])
    ok.append(sonuc(f"siperlik: it + {tw:.0f} derece cevir (yon {g[1]})", g[0], h, 1.0))
    # boyunlu tup kapagi: arkasi kalkik, on dil once yarigina, sonra arkasi bastirilinca boncuk tik diye oturur
    import tube as T
    piv = (P.LID_X1 + T.LID_TNG[0], 0, float(T._surf_z(P.LID_X1, 0)) - 1.6)
    best = None
    for a0 in (5, 7, 9):
        for dx, dz in ((1.6, 0.0), (1.6, 0.3), (2.0, 0.0), (2.0, 0.4)):
            ps = [Tr((-dx, 0, dz + 18 * (1 - i / 18))) @ Ry(a0, piv) for i in range(19)] + [Tr((-dx * (1 - i / 8), 0, dz * (1 - i / 8))) @ Ry(a0, piv) for i in range(9)] + [Ry(a0 * (1 - i / 16), piv) for i in range(17)]
            r = path("", [p("tup_kapak")], [p("kovan"), p("orta")], ps, 0.5, verbose=False)
            if best is None or r[1] < best[0][1]:
                best = (r, a0, ps)
    r, a0, ps = best
    ok.append(sonuc(f"boyunlu kapak: {a0} derece arkasi kalkik, on dil once (boncuk {T.BEAD_R})", r, tam_hacim([p("tup_kapak")], [p("kovan"), p("orta")], ps, r[4]), 1.2))      # tik boncugu esneyerek gecer
    return ok


def front_checks():
    p = lambda k: A.part(k)[0]
    ok = []
    R = lambda *a, **k: ok.append(path(*a, **k)[0])
    hwL, scL = K.hinge_hw(1)
    hw = {k: m for k, m, _ in hwL}
    body = p("kopru_govde")
    ps = [Tr((-10.3, 0, 30 * (1 - i / 30))) for i in range(31)] + [Tr((-10.3 * (1 - i / 12), 0, 0)) for i in range(13)]
    R("M5 somun -> kulak cebi (ustten birak, one sur)", [hw["M5_somun_1"]], [body], ps, 0.45)
    tb = [A.place_tube(p(k), 1, 64) for k in ("orta", "kovan", "siperlik", "goz_lastigi", "on_lastik", "tup_kapak")]
    R("sol tup + iki pul -> kopru (alttan-disaridan)", tb + [hw["M5_puli_on_1"], hw["M5_puli_arka_1"]], [body, hw["M5_somun_1"]], line((0, 0.41, -0.91), 45), 0.45)
    nm, (h, b), d, pos, dr = scL[0]
    d, pos = np.array(d, float), np.array(pos, float)
    drv = S.m_cyl(pos - d * 2.8, pos - d * 90, 2.0)
    obs = [body, A.place_tube(p("orta"), 1, 64), A.place_tube(p("siperlik"), 1, 64), hw["M5_puli_on_1"], hw["M5_puli_arka_1"], hw["M5_konik_1"], hw["M5_somun_1"] - S.m_cyl(pos + d * 20, pos + d * 32, 2.7)]
    R("M5x30 mentese civatasi + alyan (onden)", [h + b, drv], obs, line(-d, 40), 0.45)
    bp = {k: m for k, m, _ in K.bridge_parts()}
    R("IR takozu (onden)", [p("ir_tutucu")], [body], line((1, 0, 0), 30), 0.75)
    R("IR yildiz (onden)", [bp["ir_yildiz"]], [body, p("ir_tutucu")], line((1, 0, 0), 30), 0.45)
    R("TIR lens (onden)", [bp["tir_lens"]], [body, bp["ir_yildiz"]], line((1, 0, 0), 30), 0.45)
    cap = p("kopru_kapak")
    R("enkoder -> kapak (alttan)", [bp["enkoder"]], [cap], line((0, 0, -1), 30), 0.45)
    R("enkoder somunu (ustten)", [bp["enkoder_somunu"]], [cap], line((0, 0, 1), 25), 0.45)
    R("tac (ustten)", [p("tac")], [cap, bp["enkoder_somunu"]], line((0, 0, 1), 25), 0.45)
    # kapak: one kalkik, pimler olukta kayar, sonra pim etrafinda iner
    pin = (P.PIN_X, 0, P.PIN_Z)
    dx = lambda t: float(np.interp(t, [0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 45.0], [0, 0, -0.08, -0.3, -0.42, -0.6, -0.8, -0.8, -1.0]))      # inerken geri kayar, son derecelerde one gelir
    obs = [body, p("ir_tutucu"), bp["ir_yildiz"], bp["tir_lens"]] + [A.place_tube(p(k), s, 64) for s in (1, -1) for k in ("tup_kapak", "orta", "kovan")]
    for s in (1, -1):
        obs += [m for k, m, _ in K.hinge_hw(s)[0]] + [h + b for _, (h, b), *_ in K.hinge_hw(s)[1]]                             # M5 somun, pul, civata TAKILI
    a0 = 40
    ps = [Tr((14 * (1 - i / 14) + dx(a0), 0, 0)) @ Ry(-a0, pin) for i in range(15)] + [Tr((dx(t), 0, 0)) @ Ry(-t, pin) for t in list(np.arange(39, 12, -1.5)) + list(np.arange(12, -0.01, -0.5))]
    mv = [cap, bp["enkoder"], bp["enkoder_somunu"], p("tac")]
    r = path("", mv, obs, ps, 0.45, verbose=False)
    ok.append(sonuc(f"kopru kapagi: onu {a0} derece kalkik, pimler oluga, indir", r, tam_hacim(mv, obs, ps, r[4]), VLIM))
    for nm, (h, b), d, pos, dr in K.bridge_screws():
        d, pos = np.array(d, float), np.array(pos, float)
        drv = S.m_cyl(pos - d * 2.7, pos - d * 60, 2.2)
        cl = S.m_cyl(pos, pos + d * 9, 1.6)
        R(f"{nm} + tornavida (onden)", [h + b, drv], [cap, body - cl, bp["tir_lens"]], line(-d, 25), 0.45)
    R("yuz maskesi TPU (onden)", [p("yuz_maske")], [body, cap, bp["tir_lens"]] + [h + b for _, (h, b), *_ in scL], line((1, 0, 0), 25), 1.0)
    # catal
    fo = {k: m for k, m, _ in K.fork_hw()[0]}
    fs = {k: (h, b, np.array(d, float), np.array(pos, float)) for k, (h, b), d, pos, dr in K.fork_hw()[1]}
    R("M4 somun -> kulak cebi (icten)", [fo["M4_somun_1"]], [body], line((0, -1, 0), 9.0), 0.45)
    R("catal + pullar -> kopru (arkadan)", [p("catal"), fo["M4_genis_1"], fo["M4_genis_-1"]], [body, cap, fo["M4_somun_1"], fo["M4_somun_-1"]], line((-1, 0, 0), 50), 0.45)
    h, b, d, pos = fs["M4x12_catal_1"]
    drv = S.m_cyl(pos - d * 2.3, pos - d * 60, 1.6)
    R("M4x12 + alyan (yandan)", [h + b, drv], [body, p("catal"), fo["M4_konik_1"], fo["M4_genis_1"], A.place_tube(p("orta"), 1, 70)], line(-d, 25), 0.45)
    for s in (1, -1):
        h, b, d, pos = fs[f"M5x20_catal_{s}"]
        R(f"M5x20 alti kose {'sol' if s > 0 else 'sag'} (kollar arasindan disa)", [h + b], [p("catal"), p("cekirdek")], line(-d, 24.5), 0.45)
    R("topuz (sagdan)", [p("topuz"), fo["M5_somun_ust_-1"]], [p("cekirdek"), p("catal"), fo["M5_genis_dis_-1"]], line((0, -1, 0), 30), 0.45)
    R("sol topuz (soldan)", [p("topuz_sol"), fo["M5_somun_ust_1"]], [p("cekirdek"), p("catal"), fo["M5_genis_dis_1"]], line((0, 1, 0), 30), 0.45)
    # catal -> cekirdek: pilonlarin arasina onden
    R("catal -> pilonlar arasi (onden)", [p("catal"), fo["M5_genis_ic_1"], fo["M5_genis_ic_-1"]], [p("cekirdek")], line((1, 0, -0.3), 50), 0.45)
    return ok


def core_checks():
    """cekirdek: T uclari ve ped kafa tarafindan; ic kapak seridi bandin ic yuzunden."""
    import bant as BN
    import guide as GU
    p = lambda k: A.part(k)[0]
    ok = []
    R = lambda *a, **k: ok.append(path(*a, **k)[0])
    near = S.m_box(-75, 30, -60, 60, 0, 110)
    c1 = BN.path(1)
    core = p("cekirdek")
    # sinir 0.75: TPU ucundaki 0.3 mm boncuk oluga girerken esner
    R("kablo bandi T ucu -> sol yuva (kafa tarafindan)", [p("kablo_bandi") ^ S.m_box(-60, 30, 20, 60, 0, 110)], [core], line((-1, 0, 0), 14), 0.75)
    R("sag kanat T ucu -> sag yuva (kafa tarafindan)", [p("sag_kanat") ^ S.m_box(-60, 30, -60, -20, 0, 110)], [core], line((-1, 0, 0), 14), 0.75)
    R("ust baglanti T ucu -> ust yuva (kafa tarafindan)", [p("ust_baglanti")], [core], line((-1, 0, 0), 14), 0.75)
    R("yuva tapasi -> alt yuva (kafa tarafindan)", [p("yuva_tapa")], [core], line((-1, 0, 0), 14), 0.75)
    R("ped TPU -> cekirdek (kafa tarafindan bastir)", [p("ped")], [core] + [p(k) ^ near for k in ("kablo_bandi", "sag_kanat", "ust_baglanti", "yuva_tapa")], line((-1, 0, 0), 14), 0.9)
    # ic kapak seridi: ortadan bir dilim, kendi normali yonunde bastirilir
    for s0 in (60.0, 150.0):
        i = int(np.argmin(np.abs(c1["s"] - s0)))
        q = c1["p"][i]
        cut = S.m_box(q[0] - 9, q[0] + 9, q[1] - 9, q[1] + 9, q[2] - 25, q[2] + 25)
        R(f"bandin ic kapagi TPU (s={s0:.0f}, kafa tarafindan bastir)", [p("bant_ic_kapak") ^ cut], [p("kablo_bandi")], line(-c1["n"][i], 8, step=0.4), 0.9)
    return ok


def rear_checks():
    import rear as RR
    p = lambda k: A.part(k)[0]
    rp = {k: m for k, m, _ in K.rear_parts()}
    sc = {k: (h + b, np.array(d, float), np.array(pos, float), dr) for k, (h, b), d, pos, dr in K.rear_screws()}
    ok = []
    R = lambda *a, **k: ok.append(path(*a, **k)[0])
    nR = np.array([P.RM_S, 0, P.RM_C])
    nL = np.array([-P.RM_S, 0, P.RM_C])
    uR = np.array([P.RM_C, 0, -P.RM_S])
    base = p("arka_taban")
    R("hucre -> batarya kutusu (ustten)", [rp["hucre"]], [base], line(nR, 40), 0.45)
    deck = p("batarya_kapagi")
    wt = sum(RR.DECK_TNG) / 2
    ax = np.array(RR.bay(S.m_box(P.CELL_U[1] + 0.5, P.CELL_U[1] + 0.51, 0, 0.01, wt, wt + 0.01), 1).bounding_box()[:3])
    best = None
    for a0 in (6, 8, 10):
        up = 0.35                                          # sag duvarin ustune surtmesin: diller girene kadar hafif yukarida
        ps = [Tr(nR * (20 * (1 - i / 10) + up) - uR * 2.0) @ Ry(a0, ax) for i in range(11)] + [Tr(nR * up - uR * 2.0 * (1 - i / 6)) @ Ry(a0, ax) for i in range(7)] + [Tr(nR * up * (1 - i / 12)) @ Ry(a0 * (1 - i / 12), ax) for i in range(13)]
        r = path("", [deck], [base, rp["hucre"]], ps, 0.45, verbose=False)
        if best is None or r[1] < best[0][1]:
            best = (r, a0, ps)
    r, a0, ps = best
    ok.append(sonuc(f"batarya kapagi: {a0} derece egik, diller sag duvara, indir", r, tam_hacim([deck], [base, rp["hucre"]], ps, r[4]), VLIM))
    R("Pi 5 + sogutucu (ustten)", [rp["pi5"], rp["sogutucu"]], [base, deck], line(nL, 40), 0.45)
    inn = [base, deck, rp["pi5"], rp["sogutucu"], rp["gpio_yuva"], rp["gpio_teller"], rp["hucre"]] + [rp[b[0]] for b in K.BOARDS] + [rp["sarj_karti"]]
    for k in sc:
        if k.startswith("M2.5x5_pi"):
            m, d, pos, dr = sc[k]
            drv = S.m_cyl(pos - d * 2.7, pos - d * 70, 2.2)
            cl = S.m_cyl(pos, pos + d * 6, 1.8)
            R(f"{k} + tornavida (ustten)", [m, drv], [base - cl, deck, rp["pi5"], rp["sogutucu"]], line(-d, 25), 0.45)
        if k.startswith("M2.5x6_kapak"):
            m, d, pos, dr = sc[k]
            drv = S.m_cyl(pos - d * 2.7, pos - d * 70, 2.2)
            cl = S.m_cyl(pos, pos + d * 7, 1.8)
            R(f"{k} + tornavida (ustten)", [m, drv], [base - cl, deck, rp["pi5"], rp["gpio_yuva"], rp["gpio_teller"]], line(-d, 25), 0.45)
    shell = p("arka_kabuk")
    # bandin ayaklari pimlere: tabanin ustunden (disaridan kafaya dogru) bastirilir; kabuk bunun ustune kapanir
    loc = np.linalg.inv(np.vstack([RR._place(RR.origin_x()), [0, 0, 0, 1.0]]))[:3]
    leg = p("kablo_bandi").transform(loc) ^ S.m_box(-90, -30, -60, 60, -40, 40)
    best = path("", [leg ^ S.m_box(-59.5, 0, -60, 60, -40, 40)], [base], line(nL, 12), 0.45, verbose=False)
    print(f"{'TAMAM' if best[0] else 'TAKILIYOR':9s} kablo bandinin ayaklari -> pimler (disaridan bastir){'':3s} batma {best[1]:.2f} yer {None if best[3] is None else np.round(best[3],1)}")
    ok.append(best[0])
    inn = inn + [leg]
    ax = (66.2, 0, float(RR.base_z(66.2, top=False)))
    best = None
    for a0 in (8, 11, 14, 17, 20):
        for dx in (3.0, 3.8, 4.6):
            for dz in (-0.8, 0.0, 3.0):                            # -0.8: tirnak taban kenarinin hafifce altindan girer (elle oyle yapilir)
                ps = [Tr(np.array([dx, 0, dz]) * (1 - i / 8)) @ Ry(a0, ax) for i in range(9)] + [Ry(a0 * (1 - i / 24), ax) for i in range(25)]
                r = path("", [shell, rp["anahtar"]], inn, ps, 0.45, verbose=False)
                h = tam_hacim([shell, rp["anahtar"]], inn, ps, r[4]) if r[1] <= 0.61 else (99.0, None, None)
                if best is None or h[0] < best[2][0]:
                    best = (r, a0, h)
    r, a0, h = best
    ok.append(sonuc(f"dis kabuk: sag tirnaklar + {a0} derece kapan", r, h, VLIM))
    for k in sc:
        if k.startswith("M3x8h"):
            m, d, pos, dr = sc[k]
            drv = S.m_cyl(pos - d * 0.2, pos - d * 60, 2.5)
            cl = S.m_cyl(pos, pos + d * 9.5, 1.9)
            R(f"{k} + tornavida (kafa tarafindan)", [m, drv], [base, shell - cl], line(-d, 25), 0.45)
    for n in ("yastik_sol_ust", "yastik_sol_alt"):
        R(f"{n} TPU (kafa tarafindan bastir)", [p(n)], [base, shell], line(-nL, 25), 1.6)
    return ok


if __name__ == "__main__":
    w = sys.argv[1:] or ["tube", "front", "core", "rear"]
    res = []
    for k in w:
        print(f"--- {k}")
        res += {"tube": tube_checks, "front": front_checks, "core": core_checks, "rear": rear_checks}[k]()
    print("SONUC:", sum(res), "/", len(res), "tamam")
