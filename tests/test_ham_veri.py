import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import ham_veri as hv


def test_levels_dark_room_records_real_darkness():
    assert hv.levels(66000, 21.8) == [("gece66", None, None, 300), ("gece33", 33000, 22.26, 200)]


def test_levels_lit_room_simulates_darkness():
    """otomatik 10 ms x 8: referans + 8/32/128 kat az isik; cok kisa pozlama (<60 us) atlanir"""
    v = hv.levels(10000, 8.0)
    assert [n for n, *_ in v] == ["ref", "k8", "k32"]
    assert v[1][1] == round(80000 / 8 / 22.26)


def test_still_detects_moved_camera():
    rng = np.random.default_rng(0)
    from nvg import pipeline as pl
    scene = 30 * pl.box_blur(rng.uniform(0, 1, (300, 300)).astype(np.float32), 5)
    a, b = scene[20:260, 20:260], scene[20:260, 24:264]
    n = lambda: rng.normal(0, 0.1, (240, 240)).astype(np.float32)
    assert hv.still(a + n(), a + n()) and not hv.still(a + n(), b + n())


def test_lens_cap_check():
    cap = np.random.default_rng(1).normal(256.8, 0.1, (240, 240))
    assert hv.capped(cap)
    assert not hv.capped(cap + 3.8)                        # karanlik oda kapak degildir
    leak = cap.copy()
    leak[:40, :40] += 4                                    # kenardan isik siziyor
    assert not hv.capped(leak)


class _SceneCam:
    """light: her otomatik pozlama sorgusunda sahnenin pozlama x kazanci (us)"""
    def __init__(self, light):
        self.light = iter(light)

    def set(self, exp, gain):
        if exp is None:
            self.md = {"ExposureTime": 10000, "AnalogueGain": next(self.light) / 10000, "Lux": 1.0}
        else:
            self.md = {"ExposureTime": exp, "AnalogueGain": gain}
        return self.md

    def frames(self, n):
        p = np.full((4, 252, 338), 2400, np.uint16)
        for i in range(n):
            yield p, i / 15, self.md


def test_scene_flags_light_change(tmp_path):
    """14 Ara: kayit surerken isik kapandi, referans ile karanlik seviyeler farkli isikta cekildi"""
    assert hv.scene(_SceneCam([80000, 80000, 82000]), tmp_path) == ""
    assert "isik" in hv.scene(_SceneCam([80000, 900000]), tmp_path)           # referanstan once degisti
    assert "isik" in hv.scene(_SceneCam([80000, 80000, 20000]), tmp_path)     # sonradan degisti


def _view(rng, dx=0, gain=1.0, n=8):
    from nvg import pipeline as pl
    big = 30 * pl.box_blur(np.random.default_rng(9).random((300, 300)).astype(np.float32), 9) + 3
    s = gain * big[30:270, 30 + dx:270 + dx]
    return s + rng.normal(0, 1.3 / n ** .5, s.shape)


def test_moved_ignores_noise_light_and_passers_by():
    rng = np.random.default_rng(2)
    a = _view(rng)
    assert not hv.moved(a, _view(rng))
    assert not hv.moved(a, _view(rng, gain=1.3))                  # isik azicik degisti
    b = _view(rng)
    b[60:180, 100:150] += 40                                      # onunden biri gecti
    assert not hv.moved(a, b)
    assert hv.moved(a, _view(rng, dx=25))
    flat = [3 + rng.normal(0, 1.3 / 8 ** .5, (240, 240)) for _ in range(2)]
    assert not hv.moved(*flat)                                    # zifiri karanlik: hareket sayma


def test_trip_records_each_place_once_then_repeats_slowly():
    """tasi -> birak -> kaydet -> bekle; ayni yerde 10 dk'da bir, en fazla 3 kayit"""
    t = hv.Trip()
    log = []

    def run(sec, moving):
        for _ in range(int(sec)):
            do = t.update(moving, 1.0)
            if do:
                log.append(do)
                t.recorded("")
    run(5, True)
    assert t.color == hv.RED
    run(8, False)
    assert log == []                                              # birakinca hemen degil
    run(10, False)
    assert log == ["kaydet"] and t.color == hv.DONE
    run(300, False)
    assert len(log) == 1
    run(1800, False)
    assert len(log) == 3                                          # 30 dk'da toplam 3
    run(3, True)
    run(20, False)
    assert len(log) == 4                                          # yeni yer


def test_trip_retries_after_bad_recording():
    t = hv.Trip()
    for _ in range(40):
        if t.update(False, 1.0):
            t.recorded("kamera oynadi")
            break
    assert t.color == hv.RED
    assert any(t.update(False, 1.0) for _ in range(40))
