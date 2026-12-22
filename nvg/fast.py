"""nvg/core.c'nin sarmalayicisi: FastCore ve FastTone, numpy surumleriyle (nvg/core.py, nvg/tone.py) ayni
sonucu ~30 kat hizli verir."""
import ctypes

import numpy as np

from nvg import core as C
from nvg import native, tone, track
from nvg.net import DEAD, LEAK, OUT

_f = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
_u = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
_s = np.ctypeslib.ndpointer(np.uint16, flags="C_CONTIGUOUS")
_F, _I = ctypes.c_float, ctypes.c_int
SIGS = {"nvg_threads": [_I], "nvg_vst": [_f, _f, _F, _F], "nvg_unvst": [_f, _f, _F, _F], "nvg_convert": [_f, _f, _F, _F, _F, _F],
        "nvg_row_fix": [_f, _f], "nvg_resample": [_f, _f, _f], "nvg_resample_wide": [_f, _f, _f],
        "nvg_place": [_f, _f, _f], "nvg_track": [_f] * 6,
        "nvg_shift": [_f, _I, _I, ctypes.c_void_p, _F], "nvg_fresh": [_u, _I, _I],
        "nvg_gate": [_f, _f, _f, _F, _F, _F, _F, _F, _I, _f], "nvg_planes": [_f] * 6 + [_F, _f],
        "nvg_unplanes": [_f, _F, _F] + [_f] * 4, "nvg_fuse": [_f] * 8 + [_u, _f, _I, _f, _f, _f],
        "nvg_despeckle": [_f, _f, _F, _F], "nvg_match_light": [_f, _f, _f, _F, _F, _f], "nvg_light_jump": [_f, _f, _f, _F, _F, _f],
        "nvg_tone_base": [_f, _F, _I, _F] + [_f] * 4, "nvg_tone_apply": [_f] * 4 + [_F, _F, _f, _I, _f, _f, _s]}
_lib = None


def load():
    """kitaplik; derlenemezse istisna (cagiran numpy cekirdegine doner)"""
    global _lib
    if _lib is None:
        lib = native.load("core", omp=True)
        for name, args in SIGS.items():
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = args, _I if name in ("nvg_track", "nvg_threads", "nvg_light_jump") else None
        _lib = lib
    return _lib


def new(*shape):
    return np.empty(shape or (track.MAX_SHIFT * 4,) * 2, np.float32)


def row_fix(s):
    out = new()
    load().nvg_row_fix(np.ascontiguousarray(s, np.float32), out)
    return out


class FastTracker(track.Tracker):
    def __init__(self):
        super().__init__()
        self.st, self.pose = np.zeros(9, np.float32), np.zeros(6, np.float32)

    def find(self, mem, cur, var, base=track.STILL, share=0.0, soft=(0.0, 0.0)):
        self.st[:] = *self.vel, self.lost, 0, 0, self.jerk, share, *soft
        ok = _lib.nvg_track(mem, cur, var, np.float32(base), self.st, self.pose)
        self.vel, self.lost = (float(self.st[0]), float(self.st[1])), int(self.st[2])
        self.score, self.z, self.jerk = (float(v) for v in self.st[3:6])
        return tuple(float(v) for v in self.pose) if ok else None


class FastCore(C.Core):
    """net: (1,32,120,120) -> (1,20,120,120), tanh uygulanmis (onnx oturumu) ya da None"""

    def __init__(self, table, net=None):
        self.lib = load()
        super().__init__(table, net)
        self.tracker = FastTracker()
        self.light = np.float32([C.LIGHT_MAX, C.LIGHT_Z, C.LIGHT_MIN, C.LIGHT_WIDE, C.LIGHT_RATE])
        self.jump = np.float32(C.JUMP)
        self.par5 = np.float32([C.MIN_WEIGHT, C.PERSIST, C.PERSIST_G, C.ADOPT, C.R_MAX])
        self.g0, self.zero = new(), np.zeros((240, 240), np.float32)
        self.inp = new(1, 32, 120, 120)

    def _convert(self, k, r):
        self.lib.nvg_convert(self.mem, self.var, *self.par, k, r)

    def _align(self, cur, share):
        pose = self.tracker.find(self.mem, cur, self.var, self.base, share, self.soft)
        if pose is None:
            return None, None
        ny, nx, self.base = C.split(pose)
        moved = cur
        if any(abs(v) > 1e-3 for v in self.base):
            moved = new()
            self.lib.nvg_place(cur, moved, np.float32(self.base))
        fresh = np.zeros(cur.shape, np.uint8)
        if ny or nx:
            self.lib.nvg_fresh(fresh, ny, nx)
            self.lib.nvg_shift(self.mem, ny, nx, moved.ctypes.data, 0.0)
            for a, v in ((self.var, 1.0), (self.hold, 0.0), (self.hid[0], 0.0), (self.hid[1], 0.0)):
                self.lib.nvg_shift(a, ny, nx, None, v)
        return moved, fresh

    def _regrid(self):
        if max(abs(v) for v in self.base[2:]) > C.TURN_MAX:
            out = new()
            self.lib.nvg_place(self.mem, out, np.float32([-v for v in self.base]))
            self.mem, self.base = out, track.STILL

    def step(self, s, k=None, r=None, share=.8):
        k, r = (k, r) if k else C.noise()
        cur, moved, fresh, self.jumped = new(), None, None, False
        self.lib.nvg_vst(np.ascontiguousarray(s, np.float32), cur, k, r)
        if self.mem is not None:
            if (k, r) != self.par:
                self._convert(k, r)
            moved, fresh = self._align(cur, share)
        self.par = (k, r)
        if moved is None:
            self._start(cur.copy())
            moved, fresh = cur, np.ones(cur.shape, np.uint8)          # tek olcum
            self._set_blur(self.speed * share)
        else:
            self._match_blur(share)
            self.jumped = bool(self.lib.nvg_light_jump(self.mem, moved, self.var, k, r, self.jump))
            if self.jumped:
                moved, fresh = self._again(cur, share, fresh)
            self.lib.nvg_match_light(self.mem, moved, self.var, k, r, self.light)
        wide = self.net is None
        self.lib.nvg_gate(moved, self.mem, self.var, 2 * r / k, self.speed, C.LEVEL, C.SLOPE, C.BLOCK_WIDE if wide else C.BLOCK, wide, self.g0)
        dg = ds = dr = self.zero
        if self.net is not None:
            self.lib.nvg_planes(moved, self.mem, self.var, self.g0, self.hold, self.hid, C.PERSIST, self.inp)
            o = np.ascontiguousarray(self.net(self.inp), np.float32)
            if o.shape != (1, 4 * OUT, 120, 120):
                raise ValueError(f"ag ciktisi {o.shape}")
            dg, ds, dr, self.hid = new(), new(), new(), new(C.HID, 240, 240)
            self.lib.nvg_unplanes(o, DEAD, LEAK, dg, ds, dr, self.hid)
        out, sigma = new(), new()
        self.lib.nvg_fuse(moved, self.mem, self.var, self.hold, self.g0, dg, ds, dr, fresh, self.table, C.LUT_SIZE, self.par5, out, sigma)
        self.lib.nvg_despeckle(out, sigma, C.SPECK, C.SPECK_KEEP)
        self.sigma = sigma
        self._regrid()
        self.lib.nvg_unvst(out, out, k, r)
        return out


class FastTone(tone.Tone):
    def index(self, s, k, r, sigma, dither):
        load()
        L, B, q, v = new(), new(), new(60, 60), new(60, 60)
        s = np.ascontiguousarray(s, np.float32)
        _lib.nvg_tone_base(s, tone.KNEE, tone.RADIUS, tone.EPS, L, B, q, v)
        self.adapt(q, v, k, r)
        par = np.float32([self.lo, self.hi, tone.KNEE, tone.GAIN, tone.NOISE_SHOWN, tone.SIGMA_NOM, tone.SPATIAL, self.detail, tone.CORE])
        o = np.empty((240, 240), np.uint16)
        _lib.nvg_tone_apply(s, L, B, sigma, k, r, np.float32(self.node), tone.BINS, par, dither, o)
        return o
