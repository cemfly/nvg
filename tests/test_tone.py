"""ton esleme: lamba, pencere, karanlik; zamanda yumusak; C ile numpy ayni"""
import numpy as np
import pytest

from nvg import core as C
from nvg import tone
from nvg.pipeline import circle_mask
from tests.test_core import _look, _scene

K, R = C.noise()
MASK = circle_mask()
SIG = np.full((240, 240), .13, np.float32)


def _run(s, n=12, t=None):
    t = t or tone.Tone()
    for _ in range(n):
        o = t(np.float32(s), K, R, SIG)
    return o, t


def test_small_lamp_does_not_wash_out_the_dark():
    """010 kaydi: kucuk lamba butun ekrani duz yesil yapiyordu, cevresinde siyah kutu olusuyordu"""
    s = _look(_scene(), 0, 0) * .15
    plain, _ = _run(s)
    s[100:106, 190:196] = 3000
    o, _ = _run(s)
    far = MASK.copy()
    far[60:146, 150:236] = False
    assert (o[MASK] > 245).mean() < .02 and o[102, 192] > 200
    assert .5 < o[far].std() / plain[far].std() < 2 and abs(o[far].mean() - plain[far].mean()) < 40
    ring = o[88:118, 178:208].copy()
    ring[10:20, 10:20] = np.nan
    assert np.nanmin(ring) > .4 * np.percentile(o[far], 5)            # hale yok


def test_bright_window_keeps_room_visible():
    room = _look(_scene(), 0, 0) * .3
    s = room.copy()
    s[60:120, 20:70] += 900
    o, _ = _run(s)
    dark = MASK.copy()
    dark[45:135, 5:85] = False
    assert np.ptp(np.percentile(o[dark], (10, 90))) > 255 * 10 / 63     # odaya en az 10 yesil basamak


def test_noise_stays_hidden_and_picture_never_clips():
    rng, t = np.random.default_rng(0), tone.Tone()
    n = lambda s: np.float32(s + rng.normal(0, .13 * .7, s.shape) * np.sqrt(K * np.maximum(s, 0) + R * R))   # noqa: E731
    flat = np.zeros((240, 240), np.float32) + .3
    o = np.stack([t(n(flat), K, R, SIG) for _ in range(20)])[10:]
    assert o[:, MASK].std(axis=0).mean() < 2.2 * 255 / 63 and o[-1][MASK].mean() < 110      # zifiri karanlik parlamaz
    o, _ = _run(_look(_scene(), 0, 0) * 2)
    assert (o[MASK] < 2).mean() < .04 and (o[MASK] > 253).mean() < .03


def test_curve_moves_smoothly_when_light_enters():
    s = _look(_scene(), 0, 0) * .5
    a, t = _run(s, 20)
    lamp = s.copy()
    lamp[90:150, 60:120] = 2500
    prev, far = a, MASK.copy()
    far[70:170, 40:140] = False
    for _ in range(15):
        o = t(np.float32(lamp), K, R, SIG)
        assert abs(o[far].mean() - prev[far].mean()) < 26              # kare basina en cok ~%10
        prev = o


def test_curve_solver_limits():
    p, cap = np.array([.5, .0, .1, .4]), np.array([.8, .8, .8, .3])
    s = tone.curve(p, cap, 1.0, 1.0)
    assert (s >= 0).all() and (s <= cap + 1e-9).all() and s.sum() == pytest.approx(1.0) and s[1] == 0
    assert np.array_equal(tone.curve(p, cap, .1, 1.0), cap)            # yer varsa kisilmaz


def test_c_version_matches():
    fast = pytest.importorskip("nvg.fast")
    try:
        fast.load()
    except Exception as e:
        pytest.skip(f"C derlenemedi: {e}")
    a, b, d = tone.Tone(), fast.FastTone(), tone.dither()
    rng, big = np.random.default_rng(1), _scene()
    for i in range(12):
        s = np.float32(_look(big, i, 2 * i) * (.2 + .3 * i) - .5)
        s[50:60, 50:60] = 100 * i
        sig = np.float32(rng.uniform(.08, .6, s.shape))
        p, q = a.index(s, K, R, sig, d), b.index(s, K, R, sig, d)
        assert q.max() < 4096 and np.abs(p.astype(int) - q).max() <= 6          # 6/16 = 0.4 parlaklik (255'te)
