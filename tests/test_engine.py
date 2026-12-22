"""0.6 hatti: yedekler, pozlama gecisi ve ana dongunun sahte kamera/ekranla bastan sona calismasi"""
import signal

import numpy as np
import pytest

from nvg import core as C
from nvg import engine as G
from nvg import raw
from nvg.config import Config
from nvg.overlay import FONT, text
from tests.test_core import _look, _scene

BIG = _scene()


def _cfg(**k):
    return Config(raw=True, core=True, dark_map="yok.npz", core_net="", **k)


def _dn(rng, i=0, us=C.REF_US, gain=C.REF_GAIN, amp=1.0):
    """gercekci ham kare: pozlama ve kazancla olcekli isaret + o kazancin gurultusu"""
    s = _look(BIG, .4 * i, .7 * i) * amp * (us * gain) / (C.REF_US * C.REF_GAIN)
    k, r = C.noise(gain, 1.0)
    return np.float32(s + rng.normal(0, 1, s.shape) * np.sqrt(k * s + r * r))


def _net(x):
    return np.zeros((1, 20, 120, 120), np.float32)


def test_picture_is_steady_across_light_and_exposure_changes():
    rng, e = np.random.default_rng(0), G.Engine(_cfg(), log=lambda *_: None)
    m = []
    for i in range(60):
        us, g = (66351, 21.787) if i < 26 else (133000, 21.787) if i < 38 else (33000, 21.787) if i < 48 else (33000, 11.0)
        idx = e.process(_dn(rng, i, us, g), us, g)
        m.append(float(idx[60:180, 60:180].mean()) / 16)
    assert idx.dtype == np.uint16 and idx.max() < len(e.lut565) and e.lut_rgb[idx].shape == (240, 240, 3)
    m = np.array(m[20:])
    assert np.abs(np.diff(m)).max() < .05 * 255
    assert e.mode == "core" and "CEKIRDEK" in e.status() and set(text("core", 20) + text("net", 20)) <= FONT.keys()


def test_works_from_starlight_to_daylight():
    rng = np.random.default_rng(1)
    for us, g, amp in ((66351, 21.787, .1), (66351, 21.787, 5), (5000, 1.0, 400), (200, 1.0, 8000)):
        e = G.Engine(_cfg(), log=lambda *_: None)
        for i in range(12):
            idx = e.process(np.minimum(_dn(rng, i, us, g, amp), 3838), us, g)
        v = idx[40:200, 40:200] / 16
        assert np.isfinite(v).all() and 15 < v.mean() < 235 and np.ptp(np.percentile(v, (5, 95))) > 12


def test_broken_net_is_dropped_and_picture_continues():
    logs, calls = [], [0]

    def broken(x):
        calls[0] += 1
        if calls[0] > 4:
            raise RuntimeError("bellek")
        return _net(x)
    rng, e = np.random.default_rng(2), G.Engine(_cfg(), logs.append, broken)
    for i in range(12):
        idx = e.process(_dn(rng, i), None, None)
    assert calls[0] == 5 and e.mode == "core" and any("bellek" in s for s in logs) and idx.shape == (240, 240)


def test_net_never_costs_frames():
    """butce ayardan degil sensorun o anki kare suresinden: aydinlikta (50 ms) sigmayan ag birakilir, karanlikta (66 ms)
    30 sn beklemeden geri gelir. Bilinmeyen sure eski davranis (core_ms)"""
    e = G.Engine(_cfg(), lambda msg: None, _net)
    e._net_frames, e.core_ms = G.WATCH, 55
    for us in (None, 0, 66666):
        e._guard(us)
        assert e.mode == "net"
    e._guard(50000)
    assert e.mode == "core"
    for us, want in ((50000, "core"), (None, "core"), (66666, "net")):
        e._guard(us)
        assert e.mode == want


def test_slow_net_rests_then_returns():
    now, slow = [0.0], [0.1]

    def net(x):
        now[0] += slow[0]
        return _net(x)
    rng, logs = np.random.default_rng(3), []
    e = G.Engine(_cfg(), logs.append, net, clock=lambda: now[0])
    modes = []
    for i in range(140):
        now[0] += .05
        if i == 60:
            slow[0] = .01                                    # sogudu, yine hizli
        if i == 100:
            now[0] += G.REST
        e.process(_dn(rng), None, None)
        modes.append(e.mode)
    assert modes[5] == "net" and modes[50] == "core" and modes[-1] == "net"
    assert sum("ag yavas" in s for s in logs) == 1           # her karede yazmaz


def test_exposure_is_not_shortened_in_the_dark():
    """karanlikta 33 ms goruntuyu yariya dusuruyor; yalniz yeterli isikta ve donerken kisalt"""
    for amp, want in ((.05, False), (1.0, True)):
        rng, e = np.random.default_rng(5), G.Engine(_cfg(), log=lambda *_: None)
        for i in range(25):
            e.process(_dn(rng, 12 * i % 60, amp=amp), None, None, 1 / 15)
            e.motion.moving, e.motion._since = True, 0.0
        assert e.short is want and (e.tone.light > 1.5) is want


def test_long_exposure_only_when_dark_and_still():
    """karanlikta kafa 2 sn duruyorsa uzun pozlama; kafa donunce hemen, isikta hic"""
    for amp, want in ((.05, True), (1.0, False)):
        rng, e = np.random.default_rng(6), G.Engine(_cfg(core_long_ms=133), log=lambda *_: None)
        still, turn = [], []
        for i in range(40):
            e.process(_dn(rng, 0, amp=amp), None, None, 1 / 15)
            still.append(e.long)
        assert not any(still[:20]) and still[-1] is want
        for i in range(8):
            e.motion.update((0, 5), 1 / 15)                  # 75 px/sn
            e.process(_dn(rng, 0, amp=amp), None, None, 1 / 15)
            turn.append(e.long)
        assert not any(turn[1:])
    rng, e = np.random.default_rng(6), G.Engine(_cfg(), log=lambda *_: None)
    for i in range(40):
        e.process(_dn(rng, 0, amp=.05), None, None, 1 / 15)
    assert not e.long                                        # ayar verilmedikce kapali


def test_missing_table_means_classic_modes():
    logs = []
    assert G.load(_cfg(core_table="yok.npz"), logs.append) is None and any("klasik" in s for s in logs)


# ---- ana dongu bastan sona
class _Req:
    def __init__(self, cam):
        self.cam = cam

    def make_array(self, name):
        if name == "main":
            return np.full((360, 240), 60, np.uint8)
        if self.cam.n > self.cam.raw_until:
            return np.zeros((1520, 3072), np.uint8)          # bozuk ham akis
        return self.cam.bayer.view(np.uint8)

    def get_metadata(self):
        return {"ExposureTime": 66351, "AnalogueGain": 21.787, "SensorTimestamp": int(self.cam.n * 66e6) + 1, "Lux": .1}

    def release(self):
        pass


class _Cam:
    """n karelik ham akis verir, sonra SIGTERM gonderir"""
    frames, raw_until = 60, 10 ** 9

    def __init__(self):
        self.n = 0
        rng = np.random.default_rng(0)
        s = np.kron(_look(BIG, 0, 0), np.ones((6, 6)))
        self.bayer = np.full((1520, 2028), 257, "<u2")
        y, x = (1520 - 1440) // 2, (2028 - 1440) // 2
        self.bayer[y:y + 1440, x:x + 1440] = np.maximum(257 + s + rng.normal(0, 8, s.shape), 0)

    def capture_request(self, wait=False):
        return "job"

    def wait(self, job, timeout=None):
        self.n += 1
        if self.n >= self.frames:
            signal.raise_signal(signal.SIGTERM)
        return _Req(self)

    def set_controls(self, c):
        pass

    def stop(self):
        pass

    close = stop


class _Lcd:
    shown = []

    def __init__(self, *a):
        _Lcd.shown = []

    def fill(self, c):
        pass

    def frame(self, buf):
        assert buf.shape == (240, 240) and buf.dtype == np.dtype(">u2")
        _Lcd.shown.append(buf.copy())

    def close(self):
        pass


def _main(monkeypatch, capsys, cam=_Cam, args=()):
    from nvg import app, camera, display
    old = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)
    real = camera.FrameSource
    monkeypatch.setattr(camera, "FrameSource", lambda cfg, log: real(cfg, log, factory=cam))
    monkeypatch.setattr(display, "GC9A01", _Lcd)
    monkeypatch.setattr(raw, "load_native", lambda log: False)
    try:
        code = app.main(["--set=raw=1", "--set=core=1", "--set=preview=0", "--set=status_every=10", "--set=core_net=", *args])
    finally:
        signal.signal(signal.SIGTERM, old[0]), signal.signal(signal.SIGINT, old[1])
    return code, capsys.readouterr().out


def test_main_loop_runs_and_stops_cleanly(monkeypatch, capsys):
    code, out = _main(monkeypatch, capsys)
    assert code == 0 and "mod CEKIRDEK" in out and "Traceback" not in out
    assert len(_Lcd.shown) > 5 and len(np.unique(_Lcd.shown[-1])) > 8


def test_main_loop_survives_raw_loss(monkeypatch, capsys):
    class Lost(_Cam):
        raw_until = 25
    code, out = _main(monkeypatch, capsys, Lost)
    last = out.strip().splitlines()[-1]
    assert code == 0 and "ISP karesine donuldu" in out and "germe" in last and "CEKIRDEK" not in last


def test_main_loop_survives_core_crash(monkeypatch, capsys):
    calls, real = [0], G.Engine.process

    def crash(self, *a):
        calls[0] += 1
        if calls[0] == 20:
            raise MemoryError("deneme")
        return real(self, *a)
    monkeypatch.setattr(G.Engine, "process", crash)
    code, out = _main(monkeypatch, capsys)
    assert code == 0 and calls[0] == 20 and "klasik modlar" in out and "Traceback" not in out
    assert len(np.unique(_Lcd.shown[-1])) > 8


@pytest.mark.parametrize("rot", [90, 180])
def test_main_loop_rotated(monkeypatch, capsys, rot):
    assert _main(monkeypatch, capsys, args=(f"--set=rotate={rot}",))[0] == 0
