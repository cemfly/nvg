import numpy as np

from tools import spi_dene as S


class _Wire:
    """good Hz'in ustunde arada bir bit bozan kablo"""
    max_speed_hz = 0

    def __init__(self, good, dead=False):
        self.good, self.dead, self.n = good, dead, 0

    def xfer2(self, b):
        self.n += 1
        b = list(b)
        if self.dead:
            return [0] * len(b)
        if self.max_speed_hz > self.good and self.n % 5 == 0:
            b[100] ^= 0b101
        return b


def _clock():
    t = [0.0]

    def f():
        t[0] += .3
        return t[0]
    return f


def test_loopback_counts_bit_errors_above_the_cable_limit():
    w = _Wire(31_250_000)
    got = {hz: S.loop(w, hz, 3, _clock()) for hz in S.HZ}
    for hz, (bits, bad) in got.items():
        assert bits > 1e5 and (bad > 0) is (hz > w.good), hz
        assert ("BOZUK" in S.verdict(bits, bad)) is (hz > w.good)
    assert "BAGLANTI YOK" in S.verdict(*S.loop(_Wire(1e9, dead=True), S.HZ[0], 3, _clock()))
    assert S.bit_errors(b"\x00\xff", b"\x01\xfe") == 2 and S.bit_errors(b"\x00\x00", b"\x00") == 8


def test_pattern_only_moves_in_the_bar():
    a, b = S.pattern(40e6, 0), S.pattern(40e6, 7)
    assert a.shape == (240, 240) and a.dtype == np.dtype(">u2")
    ys, xs = np.nonzero(a != b)
    assert len(ys) and ys.min() >= 205 and ys.max() < 213
    assert (S.pattern(50e6, 0) != a)[90:150].any()                      # hiz yazisi


def test_show_measures_frame_time():
    class Lcd:
        spi = _Wire(1e9)

        def frame(self, f):
            self.last = f
    lcd = Lcd()
    assert abs(S.show(lcd, 20e6, 5, _clock()) - 300) < 1e-6 and lcd.spi.max_speed_hz == 20_000_000 and lcd.last.shape == (240, 240)
