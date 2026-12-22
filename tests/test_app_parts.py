import time

import numpy as np
import pytest

from nvg.camera import FrameSource
from nvg.config import Config
from nvg.display import DisplayWriter, no_camera_frame
from nvg.recorder import Recorder


def test_config_env_override_and_set():
    cfg = Config.load(["--set", "spi_hz=62500000", "--set=ai=0"], env={"NVG_MAX_GAIN": "12", "NVG_KAYIT": "5"})
    assert cfg.spi_hz == 62_500_000 and cfg.ai is False
    assert cfg.max_gain == 12.0 and cfg.record_sec == 5.0


def test_frame_rate_is_one_number_and_fast_rates_are_opt_in():
    """22 Ara 2026: varsayilan uc yerde uc ayri sayiydi (sinif 20, load() 40, test 30) ve hicbiri Pi'de olculmemisti.
    Artik tek yerde: 20. 30 ve 40 yalniz istenince"""
    from nvg.camera import exposure_table, frame_limits
    on = ["--set", "raw=1", "--set", "core=1"]
    for args in ([], on):
        cfg = Config.load(args, env={})
        assert (cfg.fps, cfg.spi_hz, cfg.motion_ms) == (Config.fps, Config.spi_hz, Config.motion_ms) == (20, 40_000_000, 33)
        assert frame_limits(cfg) == (50000, 66666)
    assert Config.load(on, env={"NVG_FPS": "30"}).fps == 30 and Config.load(on + ["--set=fps=40"], env={}).motion_ms == 25
    for bad in ("fps=50", "fps=0", "min_fps=21", "min_fps=0"):
        with pytest.raises(SystemExit):
            Config.load(on + ["--set", bad], env={})
    for fps, slow in ((15, 15), (20, 15), (24, 10), (30, 15), (40, 15), (40, 40)):
        t = exposure_table(Config(fps=fps, min_fps=slow))
        assert np.all(np.diff(t["shutter"]) > 0) and len(t["shutter"]) == len(t["gain"])      # libcamera artan sira ister
        assert t["shutter"][-1] == 1_000_000 // slow and t["gain"][-1] == Config.max_analog
    assert exposure_table(Config()) == {"shutter": [100, 10000, 30000, 50000, 66666], "gain": [1.0, 2.0, 4.0, 16.0, 22.26]}


def test_config_rejects_bad_values():
    with pytest.raises(SystemExit):
        Config.load(["--set", "rotate=45"], env={})
    with pytest.raises(SystemExit):
        Config.load(["--set", "olmayan=1"], env={})


def test_recorder_writes_and_survives_write_error(tmp_path):
    rgb = np.zeros((240, 240, 3), np.uint8)
    ok = Recorder(tmp_path / "kayit", 0.0, encode=lambda a: b"jpeg", log=lambda *_: None)
    ok.offer(rgb, "durum")
    ok.close()
    assert (ok.dir / "00001.jpg").read_bytes() == b"jpeg"
    assert "durum" in (ok.dir / "log.txt").read_text(encoding="utf-8")

    def broken(_):
        raise OSError("SD kart dolu")
    logs = []
    bad = Recorder(tmp_path / "kayit", 0.0, encode=broken, log=logs.append)
    bad.offer(rgb, "durum")                      # cagiran tarafa istisna sizmamali
    bad.close()
    assert bad.failed and any("SD kart dolu" in m for m in logs)
    assert bad.dir.name == "002"                 # oturumlar sirayla numaralanir
    bad.offer(rgb, "durum")                      # kapanmis kayit sessizce yok sayar


class _FakeReq:
    def make_array(self, name):
        return np.full((360, 256), 17, np.uint8)  # YUV420 dolgulu satir adimi

    def get_metadata(self):
        return {"ExposureTime": 66000}

    def release(self):
        pass


class _FakeCam:
    def __init__(self, stall=False):
        self.stall = stall

    def capture_request(self, wait=False):
        return "job"

    def wait(self, job, timeout=None):
        if self.stall:
            raise TimeoutError("kare yok")
        return _FakeReq()

    def stop(self):
        pass

    def close(self):
        pass


def test_frame_source_reads_y_plane():
    src = FrameSource(Config(), log=lambda *_: None, factory=_FakeCam)
    src.open()
    y, md = src.read()
    assert y.shape == (240, 240) and y.dtype == np.uint8 and md["ExposureTime"] == 66000


def test_frame_source_timeout_raises():
    src = FrameSource(Config(), log=lambda *_: None, factory=lambda: _FakeCam(stall=True))
    src.open()
    with pytest.raises(TimeoutError):
        src.read(timeout=0.01)
    src.close()
    assert not src.is_open


class _RawReq:
    """Y duzlemi 50, ham kare 1000 DN; bad: paketli (beklenmeyen) ham tampon"""
    def __init__(self, bad):
        self.bad = bad

    def make_array(self, name):
        if name == "main":
            return np.full((360, 240), 50, np.uint8)
        return np.zeros((1520, 3072), np.uint8) if self.bad else np.full((1520, 2032), 1000, "<u2").view(np.uint8)

    def get_metadata(self):
        return {"ExposureTime": 66000}

    def release(self):
        pass


class _RawCam(_FakeCam):
    bad = False

    def wait(self, job, timeout=None):
        return _RawReq(self.bad)


def test_raw_frame_used():
    from nvg import raw
    src = FrameSource(Config(raw=True), log=lambda *_: None, factory=_RawCam)
    src.open()
    y, _ = src.read()
    assert src.raw_on and y.dtype == np.float32 and y.shape == (240, 240)
    assert np.allclose(y, raw.to_y(np.uint32([36000]))[0])


def test_raw_bad_buffer_falls_back_to_isp():
    logs = []
    cam = _RawCam()
    cam.bad = True
    src = FrameSource(Config(raw=True), log=logs.append, factory=lambda: cam)
    src.open()
    for _ in range(3):
        y, _ = src.read()
        assert y.dtype == np.uint8 and (y == 50).all()
    assert not src.raw_on and len([m for m in logs if "ham veri" in m]) == 1      # her karede yazmaz


class _FormatCam(_FakeCam):
    """etkin ham bicimini soyleyen kamera; sahne 257-1257 DN"""
    fmt, left, size = "SBGGR12", 0, (2028, 1520)

    def camera_configuration(self):
        return {"raw": {"format": self.fmt, "size": self.size}}

    def wait(self, job, timeout=None):
        r = _RawReq(False)
        f = np.tile(np.linspace(257, 1257, 2032).astype("<u2"), (1520, 1)) << self.left
        r.make_array = lambda name: f.view(np.uint8) if name == "raw" else np.full((360, 240), 50, np.uint8)
        return r


def test_pi5_raw_gives_the_same_picture_as_pi4():
    got = []
    for fmt, left in (("SBGGR12", 0), ("SRGGB16", 4)):
        cam, logs = _FormatCam(), []
        cam.fmt, cam.left = fmt, left
        src = FrameSource(Config(raw=True, core=True), log=logs.append, factory=lambda: cam)
        src.open()
        got.append(src.read()[0])
        assert src.raw_on and any(fmt in m for m in logs)
    assert np.array_equal(*got) and np.ptp(got[0]) > 500


@pytest.mark.parametrize("fmt,left,size", [("BGGR_PISP_COMP1", 0, (2028, 1520)), ("SBGGR12", 0, (2028, 1080)),
                                           ("SBGGR12", 4, (2028, 1520)), ("SBGGR16", 0, (2028, 1520))])
def test_unexpected_raw_layout_falls_back_instead_of_showing_garbage(fmt, left, size):
    cam, logs = _FormatCam(), []
    cam.fmt, cam.left, cam.size = fmt, left, size
    src = FrameSource(Config(raw=True), log=logs.append, factory=lambda: cam)
    src.open()
    y, _ = src.read()
    assert not src.raw_on and (y == 50).all() and len([m for m in logs if "ISP karesine" in m]) == 1


class _ExpCam(_FakeCam):
    """ham sinyal pozlamayla orantili: 66 ms'de siyahin (256.8) 40 DN ustu"""
    def __init__(self, ms=66, gain=22.0):
        super().__init__()
        self.ms, self.gain, self.sent = ms, gain, []

    def set_controls(self, c):
        self.sent.append(c)

    def wait(self, job, timeout=None):
        r = _RawReq(False)
        rng = np.random.default_rng(0)
        r.make_array = lambda name: np.floor(256.8 + 40 * self.ms / 66 + rng.random((1520, 2032))).astype("<u2").view(np.uint8)
        r.get_metadata = lambda: {"ExposureTime": self.ms * 1000, "AnalogueGain": self.gain}
        return r


def _src(cam):
    src = FrameSource(Config(raw=True), log=lambda *_: None, factory=lambda: cam)
    src.open()
    return src


def test_motion_exposure_keeps_brightness():
    cam = _ExpCam()
    src = _src(cam)
    mean = lambda: float(src.read()[0].mean())
    long_y = mean()
    for _ in range(3):
        src.set_motion(True)
    assert cam.sent == [{"ExposureTime": 33000}]             # yalniz degisince gonderilir
    assert mean() == pytest.approx(long_y, abs=0.02)         # kamera henuz gecmedi
    cam.ms = 33
    assert mean() == pytest.approx(long_y, abs=0.02)         # gecti: parlaklik ayni
    src.set_motion(False)
    assert cam.sent[1:] == [{"ExposureTime": 0}]             # 0: pozlama yine otomatik
    assert mean() == pytest.approx(long_y, abs=0.02)         # donuste de kararma yok
    cam.ms = 66
    mean()
    cam.ms = 10                                              # yerlesti: duraganda hic olcekleme yok
    assert mean() < long_y - 5


def test_motion_exposure_not_used_in_light():
    """aydinlikta otomatik pozlama zaten kisa; 33 ms'e sabitlemek onu uzatirdi"""
    cam = _ExpCam(ms=12, gain=2.0)
    src = _src(cam)
    src.read()
    src.set_motion(True)
    assert cam.sent == []


def test_light_turned_on_while_moving_releases_exposure():
    cam = _ExpCam()
    src = _src(cam)
    src.read()
    src.set_motion(True)
    cam.ms, cam.gain = 33, 1.2                               # isik acildi, kazanc dibe indi
    src.read()
    src.set_motion(True)
    assert cam.sent[-1] == {"ExposureTime": 0} and not src.motion


def test_long_exposure_changes_frame_rate_and_comes_back():
    cam = _ExpCam()
    src = FrameSource(Config(raw=True, core=True, core_long_ms=133), log=lambda *_: None, factory=lambda: cam)
    src.open()
    src.read()
    for on in (True, True, False, False):
        src.set_long(on)
    slow, back = {"FrameDurationLimits": (133000, 133000), "ExposureTime": 133000}, {"FrameDurationLimits": (50000, 66666), "ExposureTime": 0}
    assert cam.sent == [slow, back]                          # yalniz degisince gonderilir
    src.set_motion(True)
    src.set_long(True)                                       # donerken uzun pozlama yok
    assert cam.sent[2:] == [{"ExposureTime": 33000}]
    src.set_motion(False)
    src.set_long(True)
    src.linear = False                                       # cekirdek birakildi: klasik modlar uzun pozlamayi bilmez
    src.set_long(True)
    assert cam.sent[-2:] == [slow, back]


def _failing_open(src, fails):
    """_open yerine: fails(raw_on) dogruysa hata verir"""
    def op():
        if fails(src.raw_on):
            raise RuntimeError("acilamadi")
        src.cam = _RawCam()
    src._open = op


def test_raw_stream_refused_opens_with_isp():
    src = FrameSource(Config(raw=True), log=lambda *_: None)
    _failing_open(src, lambda raw_on: raw_on)
    src.open()
    assert not src.raw_on and src.read()[0].dtype == np.uint8


def test_camera_unplugged_keeps_raw_for_reconnect():
    src = FrameSource(Config(raw=True), log=lambda *_: None)
    _failing_open(src, lambda raw_on: True)
    with pytest.raises(RuntimeError):
        src.open()
    _failing_open(src, lambda raw_on: False)
    src.open()
    assert src.raw_on and src.read()[0].dtype == np.float32


class _FakeLcd:
    def __init__(self, fail=False, delay=0.0):
        self.fail, self.delay, self.frames = fail, delay, []

    def frame(self, buf):
        if self.fail:
            raise OSError("SPI hatasi")
        time.sleep(self.delay)
        self.frames.append(buf)


def test_frame_sends_c_contiguous_buffer_after_rotation():
    """rotate=90/270: lut565[rot90(idx)] Fortran sirali; spidev PyBUF_SIMPLE ile C sirali ister"""
    from nvg.display import GC9A01

    class _Spi:
        def writebytes2(self, buf):
            self.ok = memoryview(buf).c_contiguous

    class _Pin:
        def on(self):
            pass

    lcd = GC9A01.__new__(GC9A01)               # donanimsiz: sadece frame() yolunu sina
    lcd.spi, lcd.dc, lcd.cmd = _Spi(), _Pin(), lambda *a: None
    lut = np.arange(4096, dtype=">u2")
    idx = np.rot90(np.random.default_rng(0).integers(0, 4096, (240, 240)).astype(np.uint16), 1)
    buf = lut[idx]
    assert not buf.flags.c_contiguous             # hatayi tetikleyen durum gercekten olusuyor
    lcd.frame(buf)
    assert lcd.spi.ok


def test_display_writer_drops_stale_frames_and_reports_errors():
    lcd = _FakeLcd(delay=0.05)
    w = DisplayWriter(lcd)
    w.start()
    for i in range(10):                          # yazicidan hizli: aradakiler atlanir
        w.submit(np.full((240, 240), i, ">u2"))
        time.sleep(0.005)
    time.sleep(0.2)
    w.stop()
    assert 1 <= len(lcd.frames) < 10 and int(lcd.frames[-1][0, 0]) == 9

    bad = DisplayWriter(_FakeLcd(fail=True))
    bad.start()
    bad.submit(no_camera_frame())
    bad.join(1.0)
    assert isinstance(bad.error, OSError)
