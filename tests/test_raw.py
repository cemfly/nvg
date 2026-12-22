import numpy as np
import pytest

from nvg import raw


def _frame(v=256):
    return np.full((1520, 2028), v, np.uint16)


def test_bin6_centre_crop():
    f = _frame(0)
    f[40 + 6 * 10:40 + 6 * 11, 294 + 6 * 200:294 + 6 * 201] = 100      # hedef piksel (10, 200)
    s = raw.bin6_numpy(f)
    assert s.shape == (240, 240) and s.dtype == np.uint32
    assert s[10, 200] == 3600 and s.sum() == 3600


def test_bin6_saturated_no_overflow():
    assert (raw.bin6(_frame(4095)) == 4095 * 36).all()


def test_to_y_range_monotonic():
    y = raw.to_y(np.arange(0, 4095 * 36 + 1, dtype=np.uint32))
    assert y.dtype == np.float32
    assert y[256 * 36] == pytest.approx(16, abs=1e-3) and y[-1] == pytest.approx(235, abs=1e-2)
    assert (np.diff(y[200 * 36:]) >= 0).all() and y[300 * 36] > y[299 * 36] and np.isfinite(y).all()


def test_to_y_keeps_below_black():
    """karanlikta siyahin altina dusen gurultu kirpilirsa ortalama yukari kayar, sonuk isaret kaybolur"""
    n = np.random.default_rng(0).normal(256 * 36, 1.3 * 36, (240, 240)).round().astype(np.uint32)
    assert raw.to_y(n).mean() == pytest.approx(16, abs=0.02)


def test_as_bayer_accepts_padded_and_rejects_packed():
    ok = np.zeros((1520, 4064), np.uint8)                # 2028*2 + dolgu
    assert raw.as_bayer(ok).shape == (1520, 2032)
    with pytest.raises(ValueError):
        raw.as_bayer(np.zeros((1520, 3072), np.uint8))   # CSI2P paketli
    with pytest.raises(ValueError):
        raw.as_bayer(np.zeros((760, 4064), np.uint8))


def test_native_matches_numpy():
    if not raw.load_native(lambda *_: None):
        pytest.skip("C derleyici yok")
    f = np.random.default_rng(1).integers(0, 4096, (1520, 2032)).astype(np.uint16)
    assert np.array_equal(raw.bin6(f), raw.bin6_numpy(f))


def test_planes_centre_equals_bin6():
    f = np.random.default_rng(2).integers(0, 4096, (1520, 2032)).astype(np.uint16)
    p = raw.planes(f)
    assert p.shape == (4, 252, 338) and p.dtype == np.uint16
    assert np.array_equal(raw.planes_to_sums(p), raw.bin6_numpy(f))


def test_planes_saturated_no_overflow():
    assert (raw.planes(_frame(4095)) == 4095 * 9).all()


# ---- Pi 5: ayni sensor, ayni 12 bit, ama 4 bit sola yasli
def test_known_raw_formats():
    assert raw.shift_of("SBGGR12") == raw.shift_of("SRGGB12") == 0 and raw.shift_of("SBGGR16") == raw.shift_of("SGRBG16") == 4
    for bad in ("SBGGR12_CSI2P", "BGGR_PISP_COMP1", "SBGGR10", ""):
        with pytest.raises(ValueError):
            raw.shift_of(bad)


@pytest.mark.parametrize("native", [False, True])
def test_pi5_left_aligned_frame_gives_the_same_sums(native, monkeypatch):
    """22 Ara 2026: kod sola yasli kareyi bilmiyordu; hata vermeden goruntuyu duz yesile ceviriyor, C toplami tasiyordu"""
    if native and not raw.load_native(lambda *_: None):
        pytest.skip("C derleyici yok")
    if not native:
        monkeypatch.setattr(raw, "_native", None)
    f = np.random.default_rng(3).integers(0, 4096, (1520, 2032)).astype(np.uint16)
    want = raw.bin6_numpy(f)
    assert np.array_equal(raw.bin6(f << 4, 4), want) and np.array_equal(raw.bin6(f, 0), want)
    assert (raw.bin6(_frame(4095 << 4), 4) == 4095 * 36).all()
    assert np.array_equal(raw.planes(f << 4, 4), raw.planes(f))


def test_misaligned_frame_is_refused_not_shown():
    rng = np.random.default_rng(4)
    dark = np.clip(rng.normal(256.8, 8, (1520, 2028)), 0, 4095).astype(np.uint16)
    for ok in (dark, _frame(4095), np.minimum(dark * 9, 4095)):
        raw.check_level(raw.bin6_numpy(ok))
    for bad in (dark << 4, np.minimum(dark.astype(np.uint32) * 40, 65535).astype(np.uint16), dark >> 4, _frame(0)):
        with pytest.raises(ValueError):
            raw.check_level(raw.bin6_numpy(bad))
