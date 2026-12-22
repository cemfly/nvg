"""Yuzey cekirdegi: isaretli mesafe alani (SDF) + kesin boolean (manifold3d).

Dis kabuklar SDF ile kurulur (yumusak gecisler, esit et kalinligi), delik / yuva / vida gibi
olculu yerler analitik cisimlerle kesilir. Birim mm. SDF: icerisi negatif.
"""
import math
import os
import sys
import numpy as np
import trimesh
import manifold3d as mf
from skimage import measure
from scipy.interpolate import PchipInterpolator

F = np.float32
FINE = float(os.environ.get("V41_FINE", "1.0"))          # <1: ince izgara (STL cikisi icin 0.72)


# ------------------------------------------------------------------ kesin CSG agaci
# Sert kesisim / birlesim (hmax, hmin, neg) izgarada ORNEKLENMEZ: her yaprak alan ayri yuzey olur, sonra kesin boolean
# yapilir. Boylece keskin kenarlar testere disi degil, tek cizgi cikar. Yumusak islemler (smin, smax) izgarada kalir.
class Node:
    __slots__ = ("op", "ch")
    __array_ufunc__ = None                              # numpy islemine yanlislikla girerse hata ver

    def __init__(self, op, ch):
        self.op, self.ch = op, ch


def hmax(*fs):
    return Node("max", list(fs))


def hmin(*fs):
    return Node("min", list(fs))


def neg(f):
    return f.ch[0] if isinstance(f, Node) and f.op == "neg" else Node("neg", [f])


def arr(f):
    """agaci tek alana indir (yumusak islemlerin girdisi icin)."""
    if not isinstance(f, Node):
        return f
    c = [arr(x) for x in f.ch]
    if f.op == "neg":
        return -c[0]
    r = c[0]
    for x in c[1:]:
        r = np.maximum(r, x) if f.op == "max" else np.minimum(r, x)
    return r


# ------------------------------------------------------------------ izgara
class Grid:
    """X, Y, Z yayin (broadcast) dizileri: (nx,1,1), (1,ny,1), (1,1,nz)."""

    def __init__(self, lo, hi, h):
        lo, hi = np.array(lo, float), np.array(hi, float)
        h = h * FINE
        self.h, self.lo = float(h), lo
        self.n = np.ceil((hi - lo) / h).astype(int) + 1
        self.hi = lo + (self.n - 1) * h
        ax = [(lo[i] + h * np.arange(self.n[i])).astype(F) for i in range(3)]
        self.X, self.Y, self.Z = ax[0][:, None, None], ax[1][None, :, None], ax[2][None, None, :]

    def mesh(self, fn, tol=0.012):
        """fn(X, Y, Z) -> SDF ya da CSG agaci; sifir yuzeyini Manifold olarak dondur (kenarlar kapatilir)."""
        r = fn(self.X, self.Y, self.Z)
        if isinstance(r, Node):
            m = self._csg(r, tol)
            if m.is_empty():
                raise ValueError("bos hacim")
            return m.simplify(0.004)
        return self._mc(r, tol)

    def _box(self):
        return m_box(self.lo[0], self.hi[0], self.lo[1], self.hi[1], self.lo[2], self.hi[2])

    def _csg(self, f, tol):
        if not isinstance(f, Node):
            return self._leaf(f, tol)
        if f.op == "neg":
            return self._box() - self._csg(f.ch[0], tol)
        if f.op == "min":
            ms = [m for m in (self._csg(c, tol) for c in f.ch) if not m.is_empty()]
            return mf.Manifold.batch_boolean(ms, mf.OpType.Add) if ms else mf.Manifold()
        pos = [self._csg(c, tol) for c in f.ch if not (isinstance(c, Node) and c.op == "neg")]
        m = pos[0] if pos else self._box()
        for q in pos[1:]:
            m = m ^ q
        ng = [m] + [q for q in (self._csg(c.ch[0], tol) for c in f.ch if isinstance(c, Node) and c.op == "neg") if not q.is_empty()]
        return mf.Manifold.batch_boolean(ng, mf.OpType.Subtract) if len(ng) > 1 else m

    def _leaf(self, v, tol):
        """tek alan: 1B -> tam kutular, 2B -> cikinti (kontur + uzatma), 3B -> marching cubes."""
        v = np.asarray(v)
        if v.ndim < 3:
            v = np.broadcast_to(v, (1, 1, 1))
        if v.min() >= 0:
            return mf.Manifold()
        if v.max() <= 0:
            return self._box()
        ax = [i for i in range(3) if v.shape[i] > 1]
        if len(ax) == 3:
            return self._mc(v, tol)
        if len(ax) == 1:
            k = ax[0]
            q = v.ravel().astype(float)
            x = self.lo[k] + self.h * np.arange(len(q))
            cut = [x[0]] if q[0] < 0 else []
            for i in np.where(np.signbit(q[:-1]) != np.signbit(q[1:]))[0]:
                cut.append(x[i] + self.h * q[i] / (q[i] - q[i + 1]))
            if len(cut) % 2:
                cut.append(x[-1])
            out = mf.Manifold()
            for a, b in zip(cut[::2], cut[1::2]):
                lo, hi = self.lo.copy(), self.hi.copy()
                lo[k], hi[k] = a, b
                if b - a > 1e-6:
                    out = out + m_box(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
            return out
        k = [i for i in range(3) if i not in ax][0]
        q = np.squeeze(v, axis=k).astype(float)
        q = np.pad(q, 1, constant_values=max(self.h, 1e-3))
        q[np.abs(q) < 1e-6] = 1e-6
        cs = [c[:-1] for c in measure.find_contours(q, 0.0) if len(c) > 3]
        u0, v0 = self.lo[ax[0]] - self.h, self.lo[ax[1]] - self.h
        polys = [np.c_[u0 + c[:, 0] * self.h, v0 + c[:, 1] * self.h] for c in cs]
        c = mf.CrossSection(polys, mf.FillRule.EvenOdd).simplify(0.004)
        return extrude_cs(c, "xyz"[k], float(self.lo[k]), float(self.hi[k]))

    def _mc(self, r, tol):
        v = np.broadcast_to(r, tuple(self.n)).astype(F).copy()
        big = F(self.h)
        v[np.abs(v) < 2e-4] = F(2e-4)                   # dugumde tam sifir -> bozuk ucgen; onle
        for a in range(3):
            for e in (0, -1):
                s = [slice(None)] * 3
                s[a] = e
                v[tuple(s)] = np.maximum(v[tuple(s)], big)
        if v.min() >= 0:
            raise ValueError("bos hacim")
        ve, fa, _, _ = measure.marching_cubes(v, 0.0, spacing=(self.h,) * 3, gradient_direction="ascent")
        ve = ve + self.lo
        m = mf.Manifold(mf.Mesh(vert_properties=np.asarray(ve, np.float32), tri_verts=np.asarray(fa, np.uint32)))
        if m.status() != mf.Error.NoError:
            m = to_m(fix(trimesh.Trimesh(ve, fa)))
        if m.volume() < 0:
            m = mf.Manifold(mf.Mesh(vert_properties=np.asarray(ve, np.float32), tri_verts=np.asarray(fa[:, ::-1], np.uint32)))
        return m.simplify(tol) if tol else m


def extrude_cs(c, axis, a0, a1):
    """CrossSection'i eksen boyunca uzat: 'x' -> (y,z), 'y' -> (x,z), 'z' -> (x,y)."""
    m = mf.Manifold.extrude(c, a1 - a0)
    if axis == "z":
        return m.translate([0, 0, a0])
    if axis == "x":
        return m.transform(np.array([[0, 0, 1, a0], [1, 0, 0, 0], [0, 1, 0, 0]], float))
    t = m.to_mesh()                                     # (u,v,w)->(u,w,v): yansima, ucgenleri ters cevir
    v = np.asarray(t.vert_properties)[:, :3]
    w = np.c_[v[:, 0], v[:, 2] + a0, v[:, 1]]
    return mf.Manifold(mf.Mesh(vert_properties=w.astype(np.float32), tri_verts=np.asarray(t.tri_verts)[:, ::-1].astype(np.uint32)))


def fix(t):
    t.merge_vertices()
    t.update_faces(t.nondegenerate_faces())
    t.fix_normals()
    return t


def to_m(t):
    return mf.Manifold(mf.Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))


def to_t(m):
    o = m.to_mesh()
    return trimesh.Trimesh(np.asarray(o.vert_properties)[:, :3].astype(float), np.asarray(o.tri_verts), process=False)


def biggest(m):
    """en buyuk govdeyi tut (yuzen kirpinti varsa at) -> (govde, atilan hacim)."""
    ps = m.decompose()
    if len(ps) <= 1:
        return m, 0.0
    vs = [p.volume() for p in ps]
    i = int(np.argmax(vs))
    for k, p in enumerate(ps):                                 # sessizce parca atma: 1 mm3'ten buyuk her kirpinti yazilir
        if k != i and vs[k] > 1.0:
            print(f"   ! atilan yuzen govde {vs[k]:.1f} mm3  {[round(x, 1) for x in p.bounding_box()]}", file=sys.stderr, flush=True)
    return ps[i], float(sum(vs) - vs[i])


# ------------------------------------------------------------------ SDF islemleri
def smin(a, b, k):
    a, b = arr(a), arr(b)
    if k <= 0:
        return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * h * k * F(1 / 6.0)


def smax(a, b, k):
    return -smin(-arr(a), -arr(b), k)


def shell_max(*fs):
    """sert kesisim, tek alana ornekleyerek (gorunmeyen yerler). Keskin kenar onemliyse hmax kullan."""
    r = arr(fs[0])
    for f in fs[1:]:
        r = np.maximum(r, arr(f))
    return r


def pch(xs, ys):
    p = PchipInterpolator(xs, ys, extrapolate=False)
    lo, hi, ylo, yhi = xs[0], xs[-1], ys[0], ys[-1]

    def f(x):
        x = np.asarray(x)
        r = p(np.clip(x, lo, hi))
        return r.astype(F)
    return f


def sstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def sd_superell(u, v, a, b, n):
    """ustel elips (yari genislik a, yari yukseklik b, us n); eksende tam, kosede yaklasik mesafe."""
    m = np.minimum(a, b)
    r = np.power(np.power(np.abs(u) / a + F(1e-6), n) + np.power(np.abs(v) / b + F(1e-6), n), 1.0 / n)
    return (r - 1.0) * m


def sd_rrect(u, v, hu, hv, r):
    qx, qy = np.abs(u) - (hu - r), np.abs(v) - (hv - r)
    return np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2) + np.minimum(np.maximum(qx, qy), 0) - r


def sd_box(x, y, z, c, h, r=0.0):
    qx, qy, qz = np.abs(x - c[0]) - (h[0] - r), np.abs(y - c[1]) - (h[1] - r), np.abs(z - c[2]) - (h[2] - r)
    return (np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2 + np.maximum(qz, 0) ** 2)
            + np.minimum(np.maximum(np.maximum(qx, qy), qz), 0) - r)


def sd_cyl_x(x, y, z, r, x0, x1, yc=0.0, zc=0.0, e=0.0):
    """x eksenli silindir, kenar yuvarlatmasi e."""
    d = np.sqrt((y - yc) ** 2 + (z - zc) ** 2) - r
    a = np.abs(x - (x0 + x1) / 2) - (x1 - x0) / 2
    return round_and(d, a, e)


def sd_cyl_y(x, y, z, r, y0, y1, xc=0.0, zc=0.0, e=0.0):
    d = np.sqrt((x - xc) ** 2 + (z - zc) ** 2) - r
    a = np.abs(y - (y0 + y1) / 2) - (y1 - y0) / 2
    return round_and(d, a, e)


def sd_cyl_z(x, y, z, r, z0, z1, xc=0.0, yc=0.0, e=0.0):
    d = np.sqrt((x - xc) ** 2 + (y - yc) ** 2) - r
    a = np.abs(z - (z0 + z1) / 2) - (z1 - z0) / 2
    return round_and(d, a, e)


def round_and(d, a, e):
    """iki dik yari uzayin kesisimi, kenari e yaricapiyla yuvarlatilmis (tam mesafe)."""
    if e <= 0:
        return np.maximum(d, a)
    p, q = d + e, a + e
    return np.sqrt(np.maximum(p, 0) ** 2 + np.maximum(q, 0) ** 2) + np.minimum(np.maximum(p, q), 0) - e


def sd_seg2(u, v, a, b):
    """2B dogru parcasina mesafe ve parca boyunca 0..1 konumu."""
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    t = np.clip(((u - ax) * dx + (v - ay) * dy) / (dx * dx + dy * dy), 0, 1)
    return np.sqrt((u - ax - t * dx) ** 2 + (v - ay - t * dy) ** 2), t


# ------------------------------------------------------------------ analitik cisimler (Manifold)
def seg_for(r, tol=0.01):
    return int(max(24, min(256, math.ceil(math.pi / math.acos(max(1 - tol / max(r, 0.2), -1))))) // 4 * 4 + 4)


def m_cyl(p0, p1, r, r2=None, n=None):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    d = p1 - p0
    L = np.linalg.norm(d)
    c = mf.Manifold.cylinder(L, r, r if r2 is None else r2, n or seg_for(max(r, r2 or 0)))
    return _orient(c, d / L, p0)


def _orient(m, z, p):
    z = np.array(z, float)
    a = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(a, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.c_[x, y, z, np.array(p, float)]
    return m.transform(M)


def m_box(x0, x1, y0, y1, z0, z1):
    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)
    z0, z1 = min(z0, z1), max(z0, z1)
    return mf.Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def m_prism(poly, axis, a0, a1):
    """2B cokgeni eksen boyunca cek. axis 'x': (y,z); 'y': (x,z); 'z': (x,y)."""
    pts = np.asarray(poly, float)
    area = 0.5 * np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
    if area < 0:
        pts = pts[::-1]
    c = mf.CrossSection([pts])
    m = mf.Manifold.extrude(c, a1 - a0)
    if axis == "z":
        return m.translate([0, 0, a0])
    if axis == "x":                                     # (u,v,w)->(w,u,v)
        return m.transform(np.array([[0, 0, 1, a0], [1, 0, 0, 0], [0, 1, 0, 0]], float))
    M = np.array([[1, 0, 0, 0], [0, 0, 1, a0], [0, 1, 0, 0]], float)      # (u,v,w)->(u,w,v): yansima, ters cevir
    t = m.to_mesh()
    v = np.asarray(t.vert_properties)[:, :3]
    w = np.c_[v[:, 0], v[:, 2] + a0, v[:, 1]]
    return mf.Manifold(mf.Mesh(vert_properties=w.astype(np.float32), tri_verts=np.asarray(t.tri_verts)[:, ::-1].astype(np.uint32)))


def rrect_poly(hu, hv, r, cu=0.0, cv=0.0, k=10):
    pts = []
    for sx, sy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        for i in range(k + 1):
            t = math.radians(a0 + 90.0 * i / k)
            pts.append((cu + sx * (hu - r) + r * math.cos(t), cv + sy * (hv - r) + r * math.sin(t)))
    return pts


def hexagon(af, cu=0.0, cv=0.0, rot=0.0):
    rr = af / 2 / math.cos(math.pi / 6)
    return [(cu + rr * math.cos(math.radians(rot + 60 * k)), cv + rr * math.sin(math.radians(rot + 60 * k))) for k in range(6)]


def m_csk(p, d, r_hole, r_head, L):
    """havsa vida boslugu: p = bas yuzeyi merkezi, d = vidanin ilerledigi yon (birim)."""
    d = np.array(d, float) / np.linalg.norm(d)
    p = np.array(p, float)
    h = r_head - r_hole
    return m_cyl(p - 2.0 * d, p + 0.02 * d, r_head) + m_cyl(p, p + h * d, r_head, r_hole) + m_cyl(p, p + L * d, r_hole)


def mirror_y(m):
    return m.mirror([0, 1, 0])


def rot_about(m, axis, deg, p):
    p = np.array(p, float)
    a = {"x": [deg, 0, 0], "y": [0, deg, 0], "z": [0, 0, deg]}[axis]
    return m.translate(list(-p)).rotate(a).translate(list(p))


def bed(m, rots=()):
    """baski yonu: sirayla (eksen, derece); sonra tabana oturt ve ortala."""
    for ax, deg in rots:
        m = m.rotate({"x": [deg, 0, 0], "y": [0, deg, 0], "z": [0, 0, deg]}[ax])
    b = m.bounding_box()
    return m.translate([-(b[0] + b[3]) / 2, -(b[1] + b[4]) / 2, -b[2]])
