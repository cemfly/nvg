# mrender.py - Mitsuba ile urun gorseli (llvm, CPU)
import numpy as np, os, hashlib
import mitsuba as mi
mi.set_variant('llvm_ad_rgb')
from mitsuba import ScalarTransform4f as T4
from PIL import Image

PLY = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_work', 'ply'); os.makedirs(PLY, exist_ok=True)

def area_normals(tm):
    """alan agirlikli tepe normalleri (buyuk duz yuzler kenardaki kucuk ucgenlerin normaline cekilmesin)."""
    f = np.asarray(tm.faces); fn = np.asarray(tm.face_normals) * np.asarray(tm.area_faces)[:, None]
    vn = np.zeros((len(tm.vertices), 3))
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    ln = np.linalg.norm(vn, axis=1); ln[ln == 0] = 1.0
    return vn / ln[:, None]

def write_ply(path, tm):
    v = np.asarray(tm.vertices, '<f4'); n = np.asarray(area_normals(tm), '<f4'); f = np.asarray(tm.faces, '<i4')
    hdr = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\n"
           "property float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\n"
           f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n")
    vd = np.hstack([v, n]).astype('<f4')
    fd = np.zeros(len(f), dtype=[('n', 'u1'), ('i', '<i4', (3,))]); fd['n'] = 3; fd['i'] = f
    with open(path, 'wb') as fh:
        fh.write(hdr.encode('ascii')); fh.write(vd.tobytes()); fh.write(fd.tobytes())

def ply_of(tm, name):
    p = os.path.join(PLY, name+'.ply'); write_ply(p, tm); return p

def mat(kind, rgb=(0.5, 0.5, 0.5), alpha=0.25):
    c = {'type': 'rgb', 'value': list(map(float, rgb))}
    if kind == 'diffuse': return {'type': 'diffuse', 'reflectance': c}
    if kind == 'satin':   return {'type': 'roughplastic', 'distribution': 'ggx', 'alpha': alpha, 'int_ior': 1.49, 'diffuse_reflectance': c}
    if kind == 'gloss':   return {'type': 'plastic', 'int_ior': 1.5, 'diffuse_reflectance': c}
    if kind == 'metal':   return {'type': 'roughconductor', 'material': 'Al', 'distribution': 'ggx', 'alpha': alpha}
    if kind == 'glass':   return {'type': 'plastic', 'int_ior': 1.7, 'diffuse_reflectance': {'type': 'rgb', 'value': [0.004, 0.006, 0.012]}}
    raise ValueError(kind)

def _srgb(l):
    l = np.clip(l, 0, 1); return np.where(l <= 0.0031308, 12.92*l, 1.055*np.power(l, 1/2.4)-0.055)
def _lin(s):
    s = np.asarray(s, float); return np.where(s <= 0.04045, s/12.92, ((s+0.055)/1.055)**2.4)

def render(objs, eye, target, fov=28.0, size=(1200, 900), spp=96, up=(0, 0, 1), env=0.32,
           key=10.0, fill=2.2, rim=7.0, bg_top=(246, 246, 244), bg_bot=(214, 216, 220), out=None, exposure=1.0):
    """objs: [(ply_path, bsdf_dict)]"""
    eye = np.array(eye, float); tgt = np.array(target, float); d = eye-tgt; dist = np.linalg.norm(d); d /= dist
    upv = np.array(up, float); right = np.cross(upv, d); right /= np.linalg.norm(right); up2 = np.cross(d, right)
    scene = {'type': 'scene', 'integrator': {'type': 'path', 'max_depth': 6, 'hide_emitters': True},
             'sensor': {'type': 'perspective', 'fov': fov, 'fov_axis': 'x',
                        'to_world': T4().look_at(origin=list(eye), target=list(tgt), up=list(up2)),
                        'film': {'type': 'hdrfilm', 'width': size[0], 'height': size[1], 'pixel_format': 'rgba',
                                 'rfilter': {'type': 'gaussian'}},
                        'sampler': {'type': 'independent', 'sample_count': spp}},
             'env': {'type': 'constant', 'radiance': {'type': 'rgb', 'value': [env]*3}}}
    Ld = dist*1.5
    def area(dirv, s, rad):
        dirv = np.asarray(dirv, float); dirv /= np.linalg.norm(dirv); pos = tgt+Ld*dirv
        return {'type': 'rectangle', 'to_world': T4().look_at(origin=list(pos), target=list(tgt), up=list(up2)).scale([s, s, 1]),
                'emitter': {'type': 'area', 'radiance': {'type': 'rgb', 'value': [rad]*3}}}
    scene['key'] = area(0.55*d-0.75*right+0.6*up2, Ld*0.30, key)       # sol-ust-on (kameraya gore)
    scene['fill'] = area(0.8*d+0.8*right-0.05*up2, Ld*0.45, fill)       # sag
    scene['rim'] = area(-0.7*d+0.3*right+0.7*up2, Ld*0.30, rim)        # arka-ust
    for i, (pp, bsdf) in enumerate(objs):
        scene[f'o{i}'] = {'type': 'ply', 'filename': pp, 'bsdf': bsdf, 'face_normals': False}
    sc = mi.load_dict(scene)
    img = np.array(mi.render(sc, spp=spp))
    rgb, a = img[..., :3], np.clip(img[..., 3:4], 0, 1)
    H, W = rgb.shape[:2]
    t = np.linspace(0, 1, H)[:, None, None]
    bg = _lin(np.array(bg_top)/255.0)*(1-t)+_lin(np.array(bg_bot)/255.0)*t
    lin = rgb*exposure + (1-a)*bg
    out_img = Image.fromarray((_srgb(lin)*255+0.5).astype(np.uint8))
    if out: out_img.save(out)
    return out_img
