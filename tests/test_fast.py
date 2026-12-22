"""C cekirdegi numpy referansiyla ayni mi? Derleyici yoksa atlanir (Pi'de gcc; PC'de NVG_CC)."""
import time

import numpy as np
import pytest

from nvg import core as C
from nvg import fast, track
from nvg.config import ROOT
from nvg.net import Net, planes
from nvg.memory import unshuffle
from nvg.pipeline import row_fix, shift_fill
from tests.test_core import _look, _noisy, _scene

try:
    fast.load()
except Exception as e:
    pytest.skip(f"C derlenemedi: {e}", allow_module_level=True)
TABLE = C.load_table(ROOT / "models/nvg_tablo.npz")
K, R = C.noise()


def _state(seed=0, n=8):
    """birkac kare calismis cekirdek + yeni kare (VST)"""
    rng, big = np.random.default_rng(seed), _scene()
    c = C.Core(TABLE)
    for i in range(n):
        c.step(_noisy(_look(big, .8 * i, -1.7 * i), rng))
    return c, C.vst(_noisy(_look(big, .8 * n + .3, -1.7 * n, .003), rng), K, R)


def _near(a, b, tol, share=0.0):
    d = np.abs(np.asarray(a, np.float64) - b)
    assert np.quantile(d, 1 - share) < tol, (d.max(), np.quantile(d, 1 - share))


def test_basic_maps():
    s = np.float32(np.random.default_rng(1).gamma(.6, 40, (240, 240)) - 4)
    v, o = fast.new(), fast.new()
    fast._lib.nvg_vst(s, v, K, R)
    _near(v, C.vst(s, K, R), 1e-3)
    fast._lib.nvg_unvst(v, o, K, R)
    _near(o, C.unvst(v, K, R), 2e-2)
    _near(fast.row_fix(s), row_fix(s), 1e-3)


def test_resample_shift_fresh():
    a, b = np.random.default_rng(2).normal(0, 3, (2, 240, 240)).astype(np.float32)
    for p in ((.3, -.45, 0, 0), (-3.7, 12.2, .02, -.01), (55.1, -48.9, -.05, .03), (0, 0, .004, 0)):
        o = fast.new()
        p = track.pose6(*p, .004, -.007)
        fast._lib.nvg_resample(a, o, np.float32(p))
        _near(o, track.resample(a, *p), 4e-3, share=1e-4)
    for dy, dx in ((0, 0), (3, -5), (-7, 2), (60, 60), (-60, 0)):
        x, f = a.copy(), np.zeros((240, 240), np.uint8)
        fast._lib.nvg_shift(x, dy, dx, b.ctypes.data, 0.0)
        fast._lib.nvg_fresh(f, dy, dx)
        assert np.array_equal(x, shift_fill(a, dy, dx, b))
        assert np.array_equal(f > 0, shift_fill(np.zeros_like(a), dy, dx, np.ones_like(a)) > 0)
        x = a.copy()
        fast._lib.nvg_shift(x, dy, dx, None, 1.0)
        assert np.array_equal(x, shift_fill(a, dy, dx, np.ones_like(a)))


def test_tracker_same_pose():
    big, rng = _scene(), np.random.default_rng(3)
    m = np.float32(C.vst(_look(big, 0, 0), K, R) + rng.normal(0, .2, (240, 240)))
    v = np.full_like(m, .04)
    for y, x, th, zm in ((0, 0, 0, 0), (2.3, -9.6, .01, 0), (-31.4, 22.2, -.004, .006), (.4, .1, 0, -.004)):
        c = C.vst(_noisy(_look(big, y, x, th, zm), rng), K, R)
        a, b = track.Tracker(), fast.FastTracker()
        p, q = a.find(m, c, v), b.find(m, c, v)
        assert np.abs(np.array(p) - q)[:2].max() < .02 and np.abs(np.array(p) - q)[2:].max() < 2e-4
        assert a.lost == b.lost == 0 and abs(a.score - b.score) < .01 and abs(a.jerk - b.jerk) < .02
    blur = lambda x, v: np.maximum(sum(_look(big, 0, x + v * u) for u in (-.4, -.2, 0, .2, .4)) / 5, 0)      # noqa: E731
    person = np.maximum(_look(big, 0, 3), 0)
    person[40:, 50:170] = 3 * np.maximum(_look(big, 9, 40), 0)[40:, 50:170]
    for frame, vel, share, soft in ((blur(14, 14), (0, 0), 1.0, (0, 0)), (blur(12, 12), (0, -13), 1.0, (0, 5)),
                                    (_look(big, 0, 0), (0, -9), .8, (2, 9)), (person, (0, -3), .8, (0, 0))):
        c = C.vst(_noisy(frame, rng), K, R)
        a, b = track.Tracker(), fast.FastTracker()
        a.vel = b.vel = vel
        p, q = a.find(m, c, v, track.STILL, share, soft), b.find(m, c, v, track.STILL, share, soft)
        assert np.abs(np.array(p) - q)[:2].max() < .02 and np.abs(np.array(p) - q)[2:].max() < 2e-4
        assert a.lost == b.lost == 0 and abs(a.jerk - b.jerk) < .02


def _turn(big, pos, rng, share=1.0):
    """kamera saga giderken bulanik kareler: (kare, keskin konum, kare basina kayma)"""
    for i, x in enumerate(pos):
        v = x - pos[i - 1] if i else 0.0
        s = sum(_look(big, 0, x - 60 + v * share * u) for u in (-.4, -.2, 0, .2, .4)) / 5
        yield _noisy(np.maximum(s, 0), rng), v


def test_tracker_is_exact_while_the_view_is_blurred():
    """22 Ara 2026: keskin hafiza bulanik kareyle dogrudan karsilastirilinca donuste 1-3 piksel kaciyordu"""
    big = _scene(620)
    for seed in (11, 12):
        c, pos, err = fast.FastCore(TABLE), [0.0] * 15 + [14.0 * i for i in range(1, 9)] + [112.0] * 4, []
        for s, v in _turn(big, pos, np.random.default_rng(seed)):
            c.step(s, share=1.0)
            err.append(abs(c.tracker.vel[1] + v))
        assert max(err[15:]) < .6 and np.median(err[15:]) < .15 and c.tracker.lost == 0


@pytest.mark.parametrize("width,speed,gain", [(60, 3, 3), (120, 5, 4), (160, 3, 5)])
def test_close_person_does_not_capture_the_tracker(width, speed, gain):
    """onunden gecen, karenin 2/3'unu kaplayan parlak ve dokulu biri: arka plan izlenmeye devam etmeli"""
    big, cloth, rng, c, err = _scene(), _scene(700, 8), np.random.default_rng(4), fast.FastCore(TABLE), []
    x = np.arange(240)
    for i in range(60):
        sway = [2 * np.sin(.35 * j) for j in (i - 1, i)]
        s, left = np.maximum(_look(big, 0, sway[1]), 0) * .4 + 2, speed * (i - 12) - width
        on = (x >= left) & (x < left + width)
        s[30:, on] = (gain * (np.maximum(cloth[100:310, 300 - left:][:, x[on]], 0) * .4 + 2))
        c.step(_noisy(s, rng))
        if i > 12:
            err.append(abs(c.tracker.vel[1] + sway[1] - sway[0]))
    assert np.median(err) < .25 and np.percentile(err, 90) < .8


def test_gate_planes_fuse():
    c, cur = _state()
    rng = np.random.default_rng(4)
    mem, var, hold, g1 = *(np.ascontiguousarray(a) for a in (c.mem, c.var, c.hold)), fast.new()
    for wide, t0 in ((True, C.BLOCK_WIDE), (False, C.BLOCK)):
        g0 = C.gate(cur, c.mem, c.var, 2 * R / K, 1.3, wide)
        fast._lib.nvg_gate(cur, mem, var, 2 * R / K, 1.3, C.LEVEL, C.SLOPE, t0, wide, g1)
        _near(g1, g0, 2e-3, share=1e-4)
    hid, inp = np.float32(rng.uniform(-1, 1, (2, 240, 240))), fast.new(1, 32, 120, 120)
    fast._lib.nvg_planes(cur, mem, var, g1, hold, hid, C.PERSIST, inp)
    _near(inp, unshuffle(planes(cur, mem, var, g1, hold, hid)), 2e-3)
    o = np.float32(np.tanh(rng.normal(0, .6, (1, 20, 120, 120))))
    want = Net(lambda _: o)(cur, mem, var, g1, hold, hid)
    got = [fast.new(), fast.new(), fast.new(), fast.new(2, 240, 240)]
    fast._lib.nvg_unplanes(o, fast.DEAD, fast.LEAK, *got)
    for a, b in zip(got, want):
        _near(a, b, 1e-5)
    f, nv, m2, v2, h2 = C.fuse(cur, mem, var, hold, g1, *want[:2])
    sg = np.sqrt(nv)
    f = f + sg * np.clip(want[2] - C.lut_correction(f, sg, TABLE), -C.R_MAX, C.R_MAX)
    m, v, h, out, sig = mem.copy(), var.copy(), hold.copy(), fast.new(), fast.new()
    par = np.float32([C.MIN_WEIGHT, C.PERSIST, C.PERSIST_G, C.ADOPT, C.R_MAX])
    fast._lib.nvg_fuse(cur, m, v, h, g1, *got[:3], np.zeros((240, 240), np.uint8), TABLE, C.LUT_SIZE, par, out, sig)
    _near(m, m2, 1e-3), _near(v, v2, 1e-5), _near(sig, sg, 1e-5)
    assert np.array_equal(h, h2)
    _near(out, f, 2e-3, share=1e-3)                        # tablo hucre sinirinda yuvarlama


LIGHT = np.float32([C.LIGHT_MAX, C.LIGHT_Z, C.LIGHT_MIN, C.LIGHT_WIDE, C.LIGHT_RATE])


def _light(mem, x, var):
    """(hafizanin, karenin) carpani; C ile numpy ayni sonucu vermeli"""
    a, b = mem.copy(), x.copy()
    fast._lib.nvg_match_light(a, b, var, K, R, LIGHT)
    for got, want in zip((a, b), C.match_light(mem, x, var, K, R)):
        _near(got, want, 2e-3)
    return C.unvst(a, K, R) / C.unvst(mem, K, R), C.unvst(b, K, R) / C.unvst(x, K, R)


def _lit(lin, gain, rng):
    return C.vst(np.float32(lin * gain + rng.normal(0, 1, lin.shape) * np.sqrt(K * lin + R * R)), K, R)


def _bright(amp=1.0, floor=20.0):
    lin = np.ascontiguousarray(_look(_scene(), 0, 0)) * np.float32(amp) + np.float32(floor)
    return lin, np.ascontiguousarray(C.vst(lin, K, R)), np.full((240, 240), .02, np.float32)


def test_light_flicker_is_matched_but_objects_are_not_absorbed():
    rng, (lin, mem, var) = np.random.default_rng(1), _bright(5, 30)
    for gain in (1.0, 1.04, np.linspace(.96, 1.05, 240)[:, None]):
        x = _lit(lin, gain, rng)
        x[100:130, 60:72] += 8                              # yuruyen insan
        m, f = _light(mem, x, var)
        left = m / (f * gain)                               # eslemeden sonra hafiza ile karenin isik orani: 1 olmali
        assert np.abs(np.median(left, axis=1) - 1).max() < .025
        assert abs(np.median(left[100:130, 60:72]) - 1) < .025          # nesnenin altindaki zemin nesneye boyanmaz


def test_small_light_drift_is_seen_without_inventing_bands():
    """lambanin %1'lik kaymasi tek blokta gurultuye gomulu, butun karede degil"""
    rng, (lin, mem, var) = np.random.default_rng(2), _bright()
    band = 1 + .02 * np.sin(np.arange(240) / 25)[:, None]
    for gain, most in ((1.005, .001), (.985, .001), (band, .009)):      # bantta kalan: kenardaki yarim blok
        m, f = _light(mem, _lit(lin, gain, rng), var)
        assert np.abs((m / (f * gain)).mean(axis=1) - 1).max() < most
        assert np.abs(m - 1).max() < .0035                  # titreme kareden cikar, hafizayi (ekrani) oynatmaz


def test_lasting_light_change_is_adopted():
    rng, (lin, mem, var) = np.random.default_rng(7), _bright()
    for _ in range(30):
        x = _lit(lin, 1.05, rng)
        fast._lib.nvg_match_light(mem, x, var, K, R, LIGHT)
    assert abs(np.median(C.unvst(mem, K, R) / lin) - 1.05) < .006


def test_large_faint_person_is_never_removed_from_the_frame():
    """48x80 piksel, zeminden %8 parlak biri: isik sanilirsa hafizaya eklenir, kareden cikarilmaz"""
    rng, (lin, mem, var) = np.random.default_rng(8), _bright(1, 100)
    s = lin.copy()
    s[80:160, 96:144] *= 1.08
    m, f = _light(mem, _lit(s, 1.0, rng), var)
    assert np.abs(f[80:160, 96:144] - 1).max() < .012


def test_close_bright_person_is_not_taken_for_light():
    rng, (lin, mem, var) = np.random.default_rng(3), _bright()
    s = lin.copy()
    s[30:, 60:160] = lin[30:, 60:160] * 3 + 10               # karenin %36'si
    m, f = _light(mem, _lit(s, 1.0, rng), var)
    assert np.abs(np.median((m / f)[:, 180:], axis=1) - 1).max() < .008


def test_result_does_not_depend_on_thread_count():
    """OpenMP yoksa (PC) sayi hep 1; varsa satirlar bolununce sonuc degismemeli"""
    lib, rng, big = fast.load(), np.random.default_rng(5), _scene()
    kare = [_noisy(_look(big, .4 * i, 1.7 * i), rng) for i in range(6)]
    got = []
    for n in (1, 4):
        lib.nvg_threads(n)
        c = fast.FastCore(TABLE)
        got.append(np.stack([c.step(s).copy() for s in kare]))
    lib.nvg_threads(3)
    _near(got[1], got[0], 2e-2, share=1e-3)


def test_despeckle_keeps_distant_lights_and_targets():
    rng = np.random.default_rng(12)
    x, s = np.float32(rng.normal(40, .4, (240, 240))), np.full((240, 240), .4, np.float32)
    x[50, 50] += 6                                          # uzaktaki isik: 15 gurultu
    x[100:104, 100:102] += 1.5                              # kucuk hedef: komsulariyla birlikte
    y = x.copy()
    fast._lib.nvg_despeckle(y, s, C.SPECK, C.SPECK_KEEP)
    _near(y, C.despeckle(x, s), 1e-4)
    assert y[50, 50] == x[50, 50] and abs(y[100:104, 100:102].mean() - x[100:104, 100:102].mean()) < .3
    assert np.abs(y - 40)[150:].max() < .85 * np.abs(x - 40)[150:].max()


@pytest.mark.parametrize("net", [False, True])
def test_long_run_matches_numpy(net):
    """donus + yana yatma + pozlama degisimi + ani kopma: iki surum ayni goruntuyu vermeli"""
    rng, big = np.random.default_rng(5), _scene()
    w = np.float32(rng.normal(0, .05, (20, 32)))
    onnx = (lambda x: np.tanh(np.einsum("oi,bihw->bohw", w, x))) if net else None
    a, b = C.Core(TABLE, Net(onnx) if net else None), fast.FastCore(TABLE, onnx)
    for i in range(40):
        s = _look(big, 1.3 * i % 70, 1.9 * i % 60, .0025 * i) if i != 25 else _look(big, 77, 5)
        k, r = (K, R) if i % 20 < 12 else C.noise(scale=2.0)
        x = _noisy(s, rng, k, r)
        p, q = a.step(x, k, r), b.step(x, k, r)
        assert np.isfinite(q).all()
        _near(q, p, .12, share=.01)
        _near(np.array(a.base), b.base, .04)
    assert np.abs(a.mem - b.mem).mean() < .02


def test_is_fast_enough():
    rng, s = np.random.default_rng(6), _look(_scene(), 0, 0)
    c, t = fast.FastCore(TABLE), []
    for _ in range(40):
        x = _noisy(s, rng)
        a = time.perf_counter()
        c.step(x)
        t.append(time.perf_counter() - a)
    print(f"C cekirdegi: {np.median(t) * 1e3:.2f} ms/kare")
    assert np.median(t) < .03


def test_place_is_sharp_and_does_not_ring():
    rng = np.random.default_rng(9)
    a = np.float32(rng.normal(60, 3, (240, 240)))
    a[100:140, 100:140] = 450                              # parlak pencere
    for p in ((.5, -.5, 0, 0), (.21, .4, .0035, -.003), (-3.2, 2.7, -.03, .01)):
        o = fast.new()
        p = track.pose6(*p, 0, .005)
        fast._lib.nvg_place(a, o, np.float32(p))
        _near(o, track.place(a, *p), 1.5e-2, share=1e-4)
        assert o.min() > a[a < 100].min() - .3 * 390                    # kubik/lanczos tasmasi sinirli
    y, x = np.mgrid[:240, :240]
    s = np.float32(np.cos(2 * np.pi * .3 * x))                          # ince cizgiler
    keep = [np.std(f(s, 0, .5)[:, 20:-20]) / np.std(s) for f in (track.resample, track.place)]
    assert keep[1] > keep[0] + .1 and keep[1] > .9


def test_wide_resample():
    a = np.random.default_rng(8).normal(0, 3, (264, 264)).astype(np.float32)
    for p in ((.4, .7, .03, -.01), (.2, .9, 0, 0)):
        o = np.empty_like(a)
        p = track.pose6(*p)
        fast._lib.nvg_resample_wide(a, o, np.float32(p))
        _near(o, track.resample(a, *p), 5e-3, share=1e-4)


def test_single_lamp_in_the_dark_is_followed():
    """zifiri karanlikta tek lamba (gercek kayit 010). 22 Ara 2026'ya kadar puan karenin kendi parlakligini saymiyordu:
    lambayi pencereye daha cok sokan yanlis kayma kazaniyor, sablonun gurultusu da ince olcumu yerinde tutuyordu.
    En buyuk hata eskiden 7-23 pikseldi, simdi 1-2"""
    y, x = np.mgrid[:620, :620]
    d, (k, r) = np.hypot((y - 200) / 1.8, x - 300), C.noise(scale=2.0)
    big = _scene(620) * .01 + np.float32(np.where(d < 9, 1500 + 60 * (x % 7), 0) + 12 / (1 + (d / 14) ** 2))
    for seed in range(4):
        rng, c, at, err = np.random.default_rng(seed), fast.FastCore(TABLE), np.zeros(2), []
        for i in range(70):
            p = np.array([3 * np.sin(.21 * i), 70 * np.sin(.05 * max(0, i - 15)) + 1.5 * np.sin(.9 * i)])
            c.step(_noisy(np.maximum(_look(big, *p), 0), rng, k, r), k, r)
            at += c.tracker.vel                                         # kamera saga: icerik sola
            err.append(np.hypot(*(at + p)))
        assert np.max(err) < 4 and np.median(err) < 2, (seed, np.round(err, 1))


def _target(net, amp, frames, draw, seed=3):
    """ayni gurultuyle hedefli/hedefsiz iki kosu: her karede ekranda kalan pay"""
    sd = np.sqrt(K * 3 + R * R)
    rng, a, b, out = np.random.default_rng(seed), fast.FastCore(TABLE, net), fast.FastCore(TABLE, net), []
    a.tracker.find = b.tracker.find = lambda *_: track.STILL
    for i in range(frames):
        n, p = np.float32(3 + rng.normal(0, sd, (240, 240))), np.zeros((240, 240), np.float32)
        box = draw(i)
        for y, x, h, w in box[1]:
            p[y:y + h, x:x + w] = amp * sd * box[0]
        d = a.step(n + p) - b.step(n)
        out.append(np.mean([d[y:y + h, x:x + w].mean() for y, x, h, w in box[1]]) / (amp * sd))
    return np.array(out)


def test_faint_walker_and_ghost_without_the_net():
    """ag Pi'de yetismezse cekirdek tek basina kalir. 5 tohum, eski -> yeni kapi: sonuk yuruyen (4x9 piksel, gurultunun
    1.5 kati) 0.38 -> 0.51, gelip duran (1 kati) 0.54 -> 0.71, arkasindaki hayalet 0.40 -> 0.25"""
    walk = lambda i: (1, [(y, int(30 + k + max(0, i - 10)), 9, 4) for y in (40, 90, 140, 190) for k in (0, 45, 90, 135)])   # noqa: E731
    assert _target(None, 1.5, 46, walk)[24:].mean() > .45
    stay = lambda i: (20 <= i < 50, [(y, x, 20, 8) for y in (40, 90, 140) for x in (45, 85, 125, 165)])                    # noqa: E731
    left = _target(None, 1.0, 68, stay)
    assert left[34:40].mean() > .63 and left[64:].mean() < .33


def _pool(gain):
    """lambanin isigi: ortasinda gain kat, uzakta 1"""
    y, x = np.mgrid[:240, :240]
    return np.float32(gain ** np.exp(-((y - 100) ** 2 + (x - 150) ** 2) / (2 * 70.0 ** 2)))


def _jump(mem, x, var):
    """C ile numpy ayni karari ve ayni hafizayi vermeli; doner: (hafiza, varyans) ya da None"""
    a, v, want = mem.copy(), var.copy(), C.light_jump(mem, x, var, K, R)
    assert bool(fast._lib.nvg_light_jump(a, x, v, K, R, np.float32(C.JUMP))) is (want is not None)
    if want is None:
        assert np.array_equal(a, mem) and np.array_equal(v, var)
        return None
    _near(a, want[0], 2e-3), _near(v, want[1], 1e-3)
    return a, v


@pytest.mark.parametrize("light", [1 / 8, .4, .6, 1.6, 4.0, _pool(8.0), 1 / _pool(8.0)])
def test_sudden_light_rescales_the_memory(light):
    rng, (lin, mem, var) = np.random.default_rng(14), _bright(1, 12)
    m, v = _jump(mem, _lit(np.minimum(lin * light, 3800), 1.0, rng), var)
    e = (m - C.vst(np.minimum(lin * light, 3800), K, R))[8:-8, 8:-8]
    assert np.median(np.abs(e)) < .35 and v.max() <= 1                  # tek karenin gurultusunde bu 0.67
    assert v.mean() > .03 if np.mean(light) > 1 else v.mean() < .04     # parlayan hafizaya daha az guven


def test_nothing_else_looks_like_sudden_light():
    """gurultu, titreme, donen kafa, yakindan gecen parlak biri, kamerayi kapatan el: hafizaya dokunulmaz"""
    rng, (lin, mem, var) = np.random.default_rng(15), _bright(1, 12)
    close, hand = lin.copy(), _look(_scene(seed=21), 0, 0) * 3 + 30
    close[20:, 60:170] = hand[20:, 60:170]
    for s in (lin, lin * 1.15, lin * .85, _look(_scene(), 25, 30) + 12, close, hand):
        assert _jump(mem, _lit(s, 1.0, rng), var) is None
    dark = np.full_like(lin, .4)                                         # zifiri karanlik: karar verecek blok yok
    assert _jump(C.vst(dark, K, R), _lit(dark * 1.6, 1.0, rng), var) is None


@pytest.mark.parametrize("gain", [8.0, 3.0, 1 / 3, 1 / 8])
def test_tracker_holds_through_a_light_change(gain):
    """isik 3-8 kat degistigi karede kafa da donuyor: konum kacmamali (karenin enerjisini sayan puan parlayan kareyi
    'uymuyor' sanip 20-60 piksel uydurabiliyordu)"""
    big = _scene() * (.3 if gain > 1 else 3) + .5
    for seed in range(3):
        rng, c, at = np.random.default_rng(seed), fast.FastCore(TABLE), 0.0
        for i in range(32):
            c.step(_noisy(_look(big, 0, 1.7 * i) * (gain if i >= 26 else 1), rng))
            at += c.tracker.vel[1]
            assert i < 4 or abs(at + 1.7 * i) < .5, (seed, i, at)


def test_picture_stays_clean_when_the_lamp_goes_out():
    """eskiden hafiza silinir, goruntu 0.5-0.8 sn tek karelik gurultuye donerdi"""
    rng, s, c = np.random.default_rng(17), _look(_scene(), 0, 0) * 3 + 20, fast.FastCore(TABLE)
    for i in range(34):
        x = s if i < 30 else s / 8
        out = c.step(_noisy(x, rng))
        if i >= 30:
            by, bx = c.base[:2]                                         # cikti hafiza izgarasinda
            x = (_look(_scene(), by, bx) * 3 + 20) / 8
            assert c.jumped is (i == 30) and (C.vst(out, K, R) - C.vst(x, K, R))[10:-10, 10:-10].std() < .3, i
