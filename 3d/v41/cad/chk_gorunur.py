"""Kablo disaridan gorunuyor mu? Dik (ortografik) bakista pikselin en onundeki parca kablo ise sayilir. mm2 olarak gorunen alan."""
import sys
import numpy as np
import mitsuba as mi
import drjit as dr
import mrender as MR
from mitsuba import ScalarTransform4f as T4
import rend as R
import sdfk as S

YON = {"on": (1, 0, 0), "on-ust 45": (1, 0, 1), "on-ust 70": (0.34, 0, 0.94), "ust": (0.02, 0, 1), "on-alt 45": (1, 0, -1), "alt": (0.02, 0, -1), "yan sol": (0.02, 1, 0), "yan sag": (0.02, -1, 0),
       "capraz ust sol": (0.8, 0.6, 0.5), "capraz ust sag": (0.8, -0.6, 0.5), "capraz alt sol": (0.7, 0.5, -0.7), "capraz alt sag": (0.7, -0.5, -0.7), "arka ust": (-0.7, 0, 0.7), "arka": (-1, 0, 0.05)}
KAB = lambda k: k.startswith(("ffc", "tel_"))


def sahne(objs, tag="g"):
    d = {"type": "scene", "integrator": {"type": "aov", "aovs": "id:shape_index,pp:position"}}
    for i, (k, m) in enumerate(objs):
        d[f"o{i:03d}"] = {"type": "ply", "filename": MR.ply_of(R.tri(m), f"{tag}_{i}"), "face_normals": True, "bsdf": {"type": "diffuse"}}
    sc = mi.load_dict(d, optimize=False)                   # ayni malzemeli parcalar birlesmesin: parca numarasi gerekli
    global SIRA
    SIRA = {int(np.array(dr.reinterpret_array(mi.UInt32, mi.ShapePtr(s)))[0]): int(s.id()[1:]) for s in sc.shapes()}      # sekil kaydi -> listedeki parca
    return sc


def bak(sc, objs, yon, c, r=130.0, px=0.25):
    """-> {ad: mm2}, resim (parca no)"""
    d = np.asarray(yon, float) / np.linalg.norm(yon)
    up = (0, 0, 1) if abs(d[2]) < 0.9 else (1, 0, 0)
    n = int(2 * r / px)
    s = mi.load_dict({"type": "orthographic", "near_clip": 0.1, "far_clip": 2000.0, "to_world": T4().look_at(origin=list(np.asarray(c) + d * 600), target=list(c), up=list(up)) @ T4().scale([r, r, 1]),
                      "film": {"type": "hdrfilm", "width": n, "height": n, "rfilter": {"type": "box"}, "pixel_format": "luminance"}, "sampler": {"type": "independent", "sample_count": 1}})
    im = np.array(mi.render(sc, sensor=s, spp=1))
    # kanal sirasi: [L, id, x, y, z]
    idx = np.round(im[..., -4]).astype(int)
    hit = np.abs(im[..., -3:]).sum(-1) > 0
    sira = np.full(max(max(SIRA), int(idx.max())) + 2, -1)
    for a, b in SIRA.items():
        sira[a] = b
    idx = np.where(hit, sira[np.maximum(idx, 0)], -1)
    o = {}
    for i, (k, _) in enumerate(objs):
        if KAB(k):
            a = float((idx == i).sum()) * px * px
            if a > 0.3:
                o[k] = round(a, 1)
    return o, idx, im[..., -3:]


def rapor(objs, c, ad, yonler=YON, r=130.0, kaydet=None):
    sc = sahne(objs)
    top = 0
    for y, v in yonler.items():
        o, idx, pos = bak(sc, objs, v, c, r)
        s = sum(o.values())
        top += s
        print(f"[{ad}] {y:16s} {s:7.1f} mm2 ", dict(sorted(o.items(), key=lambda t: -t[1])[:5]), flush=True)
        if kaydet and s > 1.0:
            import cv2
            im = np.full((*idx.shape, 3), 255, np.uint8)
            rng = np.random.default_rng(4)
            for i, (k, _) in enumerate(objs):
                im[idx == i] = (0, 90, 255) if KAB(k) else rng.integers(90, 200) * np.ones(3)
            cv2.imwrite(f"{kaydet}_{y.replace(' ', '_')}.png", im)
    print(f"[{ad}] toplam {top:.0f} mm2")


if __name__ == "__main__":
    import goruntuler as GR
    import kablo_gorsel as KG
    w = sys.argv[1:] or ["kafa", "kalkik", "kask"]
    ad = lambda L, p="": [((p + k) if p and not KAB(k) else k, m) for m, _, k in L]
    if "kafa" in w:
        L = GR.on() + GR.arka() + __import__("asm").straps()
        ob = [(k, m) for m, _, k in L] + [("ffc_" + str(i), m) for i, (m, a, *_) in enumerate(KG.hepsi(64.0))] + [("kafa", __import__("gorsel").head_mesh(1.6))]
        rapor(ob, (10, 0, 45), "kafa", kaydet="/tmp/gk_kafa" if "resim" in w else None)
    if "kask" in w:
        L = GR.kaskta()
        ob = [(k, m) for m, _, k in L] + [("ffc_" + str(i), m) for i, (m, a, *_) in enumerate(KG.hepsi(64.0, kask=True))]
        rapor(ob, (20, 0, 60), "kask", kaydet="/tmp/gk_kask" if "resim" in w else None)
