"""ikinci goz ve 1:1 olcek"""
import numpy as np
import pytest

from nvg import calib, raw
from nvg.channel import Follower, Shared
from nvg.config import Config


def test_left_preset_fills_in_and_explicit_settings_win():
    r, left = Config.load([], env={}), Config.load(["--set=channel=sol", "--set=crown=1"], env={})
    assert (r.camera_num, r.spi_bus, r.pin_dc, r.pin_rst, r.pin_bl) == (0, 0, 25, 27, 18)
    assert (left.camera_num, left.spi_bus, left.pin_dc, left.pin_rst, left.pin_bl, left.crown) == (1, 1, 23, 24, 13, True)
    used = lambda c: {c.pin_dc, c.pin_rst, c.pin_bl}                                      # noqa: E731
    spi, crown_ir_i2c = {8, 9, 10, 11, 17, 19, 20, 21}, {5, 6, 26, 12, 2, 3}
    assert not used(r) & used(left) and not (used(r) | used(left)) & (spi | crown_ir_i2c)          # hicbir pin iki kez kullanilmaz
    with pytest.raises(SystemExit):
        Config.load(["--set=channel=orta"], env={})
    for bad in ("dx=50", "dy=7"):
        with pytest.raises(SystemExit):
            Config.load(["--set", bad], env={})


def test_left_eye_follows_the_right_one_and_survives_its_death(tmp_path):
    class Lcd:
        got = []

        def set_brightness(self, v):
            self.got.append(v)
    t = [10.0]
    a, b = (Shared(s, tmp_path, lambda: t[0]) for s in ("sag", "sol"))
    f, lcd = None, Lcd()
    f = Follower(b, lcd, Config(brightness=.5))
    assert f.step() is None and lcd.got == []
    a.put(level=.1, say="ISIK 6")
    assert f.step() == "ISIK 6" and lcd.got == [.1] and f.step() and lcd.got == [.1]
    t[0] += 5
    assert f.step() is None and f.level == .1                     # sag durdu: son parlaklik kalir, eski yazi kalkar
    a.mine.write_text("{yarim")
    assert b.peer() is None
    a.close(), b.close()
    assert not list(tmp_path.iterdir())


def test_crop_offset_moves_the_window_by_whole_display_pixels():
    r = np.random.default_rng(0).integers(200, 4000, (1520, 2028), np.uint16)
    big = r[40:1480, 294 - 6 * 49:].reshape(240, 6, -1)[:, :, :6 * 338].sum(1).reshape(240, 338, 6).sum(2)
    raw.load_native(lambda *_: None)
    for f in (raw.bin6, raw.bin6_numpy):
        for dx in (-49, 0, 7, 49):
            assert np.array_equal(f(r, 0, (dx, 0)), big[:, 49 + dx:289 + dx])
        assert np.array_equal(f(r, 0, (3, 6))[:-6], f(r, 0, (3, 0))[6:])
        for bad in ((50, 0), (0, 7), (0, -7)):
            with pytest.raises(ValueError):
                f(r, 0, bad)


def test_fixed_pattern_map_moves_with_the_window():
    d = np.random.default_rng(1).normal(0, 1, (240, 240)).astype(np.float32)
    for dx, dy in ((0, 0), (5, 2), (-49, 6), (49, -6)):
        s = calib.shift_map(d, dx, dy)
        y, x = np.mgrid[:240, :240]
        ok = (y + dy >= 0) & (y + dy < 240) & (x + dx >= 0) & (x + dx < 240)
        assert np.array_equal(s[ok], d[(y + dy)[ok], (x + dx)[ok]]) and not s[~ok].any()


def test_scale_numbers_match_the_drawing():
    """v4.1 belgesindeki degerler: kamera 40.8 derece, ekran 44 derece, ~1.09 kat"""
    cam, eye = calib.nominal(), calib.focal_px(240, 2 * np.tan(np.radians(22)), 1)
    r = calib.report(cam, eye)
    assert r["kamera_gorus"] == pytest.approx(40.8, abs=.1) and r["goz_gorus"] == pytest.approx(44) and r["buyutme"] == pytest.approx(1.09, abs=.01)
    assert not r["pencere_sigar"] and r["ekran_pikseli"] == pytest.approx(221, abs=1) and r["mercek_odagi_mm"] == pytest.approx(43.6, abs=.1)
    same = calib.report(cam, cam)
    assert same["buyutme"] == 1 and same["pencere_sigar"] and same["mercek_odagi_mm"] == pytest.approx(same["simdiki_odak_mm"])
    assert calib.focal_px(100, 1.0, 5.0) == pytest.approx(500)
    assert calib.offset(5.4, -1.6) == (5, -2, True) and not calib.offset(0, 9)[2]
    f = calib.guide(np.zeros((240, 240), ">u2"), 200)
    assert list(np.nonzero(f[70])[0]) == [20, 220] and f[120, 120] == 0xFFFF


def test_scale_tool_explains_what_to_do(capsys):
    from tools import olcek
    assert olcek.main(["--goz", "200", "2.02", "3.0"]) == 0
    out = capsys.readouterr().out
    assert "olculmedi, yazili deger" in out and "buyutme: 1.0" in out and "sensorde 1520 var" in out
    assert olcek.main(["--kamera", "100", "1.0", "3.0", "--goz", "100", "1.0", "3.0"]) == 0
    assert "ayar gerekmez" in capsys.readouterr().out
    assert olcek.main([]) == 1
