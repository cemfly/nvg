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
