"""v4.1 render yardimcisi (Mitsuba). sahne: [(trimesh | Manifold, malzeme, ad)]"""
import os
import math
import numpy as np
import trimesh
import mrender as MR
import sdfk as S

OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "renders"))
os.makedirs(OUT, exist_ok=True)


def _pr(rgb, metallic, rough, spec=0.5):
    return {"type": "principled", "base_color": {"type": "rgb", "value": list(map(float, rgb))},
            "metallic": metallic, "roughness": rough, "specular": spec}


MAT = {
    "metal": _pr((0.105, 0.099, 0.093), 0.55, 0.38),            # PLA Metal Iron Gray (#43403D ~)
    "metal_dark": _pr((0.075, 0.071, 0.067), 0.50, 0.46),
    "tpu": MR.mat("satin", (0.013, 0.013, 0.014), 0.55),
    "black": MR.mat("satin", (0.012, 0.012, 0.013), 0.40),
    "glass": MR.mat("glass"),
    "pcb": MR.mat("satin", (0.015, 0.10, 0.045), 0.30),
    "gold": {"type": "roughconductor", "material": "Au", "distribution": "ggx", "alpha": 0.25},
    "steel": {"type": "roughconductor", "material": "Cr", "distribution": "ggx", "alpha": 0.22},
    "brass": {"type": "roughconductor", "material": "Cu", "distribution": "ggx", "alpha": 0.28},
    "ffc": MR.mat("satin", (0.62, 0.30, 0.06), 0.35),
    "wire": MR.mat("satin", (0.03, 0.10, 0.36), 0.40),
    "lens": MR.mat("satin", (0.03, 0.03, 0.033), 0.32),
    "screen": MR.mat("gloss", (0.02, 0.09, 0.05)),
    "batt": MR.mat("satin", (0.30, 0.33, 0.37), 0.35),
    "accent": MR.mat("satin", (0.80, 0.24, 0.03), 0.35),
    "skin": MR.mat("diffuse", (0.70, 0.69, 0.67)),
    "strap": MR.mat("satin", (0.030, 0.030, 0.032), 0.75),
    "board": MR.mat("satin", (0.02, 0.06, 0.22), 0.30),
}


def tri(m):
    return m if isinstance(m, trimesh.Trimesh) else S.to_t(m)


def fit(objs, d, up, fov, size, margin=0.92, target=None):
    pts = np.vstack([o.vertices[:: max(1, len(o.vertices) // 1500)] for o in objs])
    d = np.asarray(d, float) / np.linalg.norm(d)
    fwd = -d
    right = np.cross(fwd, np.asarray(up, float))
    right /= np.linalg.norm(right)
    upv = np.cross(right, fwd)
    th = math.tan(math.radians(fov / 2)) * margin
    tv = th * size[1] / size[0]
    t = (pts.min(0) + pts.max(0)) / 2 if target is None else np.array(target, float)
    L = 100.0
    for _ in range(8):
        v = pts - t
        x, y, z = v @ right, v @ upv, v @ fwd
        need = np.maximum(np.abs(x) / th, np.abs(y) / tv) - z
        L = float(need.max())
        if target is None:                              # siluet ortasina kaydir
            px, py = x / (z + L), y / (z + L)
            t = t + right * (px.min() + px.max()) / 2 * L + upv * (py.min() + py.max()) / 2 * L
    return t, L


def render(scene, name, direction, up=(0, 0, 1), fov=28, size=(1400, 1000), spp=64, target=None, dist=None, out=None, angle=30, margin=0.92):
    objs, tms = [], []
    for k, (m, mat, *rest) in enumerate(scene):
        t = tri(m)
        tms.append(t)
        try:
            ms = trimesh.graph.smooth_shade(t, angle=np.radians(angle)) if mat != "glass" else t
        except Exception:
            ms = t
        objs.append((MR.ply_of(ms, f"v41_{name}_{k}"), MAT[mat]))
    t, L = fit(tms, direction, up, fov, size, margin, target)
    if dist:
        L = dist
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    p = os.path.join(out or OUT, name if name.endswith(".png") else name + ".png")
    MR.render(objs, t + d * L, t, fov=fov, size=size, spp=spp, up=up, out=p)
    for o, _ in objs:
        try:
            os.remove(o)
        except OSError:
            pass
    return p, t + d * L, t
