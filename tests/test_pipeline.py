import time

import numpy as np
import pytest

from nvg import pipeline as pl
from nvg.config import Config


def test_row_fix_removes_row_offsets():
    rng = np.random.default_rng(0)
    clean = np.full((240, 240), 20.0, np.float32)
    offsets = rng.normal(0, 0.3, 240).astype(np.float32)
    y = clean + offsets[:, None]
    fixed = pl.row_fix(y)
    # gorunen cizgi: komsu satirlar arasindaki fark (once ~0.42); medyan egilimin yavas
    # dalgalanmasi (~0.1, 11 satira yayilir) cizgi olarak gorunmez
    stripes = lambda img: np.std(np.diff(img.mean(axis=1)))
    assert stripes(y) > 0.35
    assert stripes(fixed) < stripes(y) / 5        # olculen: 0.41 -> 0.057 (~7 kat)


def test_row_fix_keeps_step_edge():
    y = np.zeros((240, 240), np.float32)
    y[120:] = 10.0                             # gercek yatay kenar
    fixed = pl.row_fix(y)
    assert fixed[:118].mean() == pytest.approx(0.0, abs=0.01)
    assert fixed[122:].mean() == pytest.approx(10.0, abs=0.01)


def test_box_blur_preserves_constant_and_shape():
    y = np.full((240, 240), 7.0, np.float32)
    out = pl.box_blur(y, 3)
    assert out.shape == y.shape
    assert np.allclose(out, 7.0)


def test_build_luts_full_range():
    lut565, lut_rgb = pl.build_luts(gain=255.0 / 100.0, black=20.0)
    black_idx = 20 * pl.LUT_SCALE
    white_idx = 120 * pl.LUT_SCALE
    g6 = lambda v: (int(v) >> 5) & 0x3F
    assert g6(lut565[black_idx]) == 0
    assert g6(lut565[white_idx]) == 63          # beyaz nokta 255: ekranin tum araligi
    assert lut_rgb[white_idx, 1] == 255


def test_norm_params_maps_p1_p995():
    rng = np.random.default_rng(1)
    acc = rng.uniform(16, 26, (240, 240)).astype(np.float32)
    b, s = pl.norm_params(acc)
    assert b == pytest.approx(16.1, abs=0.15)
    assert 1.0 / s == pytest.approx(9.85, abs=0.2)


def test_norm_params_minimum_range():
    acc = np.full((240, 240), 17.0, np.float32)
    b, s = pl.norm_params(acc)
    assert s == 1.0                            # en az 1 seviye aralik: bolme hatasi yok


def test_noise_sigma_estimates_white_noise():
    rng = np.random.default_rng(2)
    scene = rng.uniform(16, 30, (240, 240)).astype(np.float32)
    acc = scene + rng.normal(0, 0.7 / np.sqrt(3), scene.shape)    # EMA(0.5) duragan gurultusu
    cur = scene + rng.normal(0, 0.7, scene.shape)
    assert pl.noise_sigma(cur.astype(np.float32), acc.astype(np.float32)) == pytest.approx(0.7, rel=0.15)


def test_make_input_clips_and_finite():
    cur = np.full((240, 240), 16.0, np.float32)
    cur[0, 0] = 255.0                          # tek parlak lamba
    acc = cur.copy()
    x = pl.make_input(cur, acc, acc, b=16.0, s=1.0, sigma=0.6)
    assert x.shape == (1, 4, 240, 240) and x.dtype == np.float32
    assert np.isfinite(x).all()
    assert x.max() <= pl.INPUT_CLIP[1] and x.min() >= pl.INPUT_CLIP[0]


class _Echo:
    """sahte YZ: EMA kanalini aynen dondurur"""
    def __init__(self, delay=0.0):
        self.delay = delay
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        return x[0, 1].copy()


def test_processor_mode_hysteresis():
    p = pl.Processor(Config(ai=True), denoiser=_Echo(), log=lambda *_: None)
    for need, mode in ((9, "ai"), (7, "ai"), (5, "normal"), (7, "normal"), (9, "ai")):
        p.need = need
        p._update_mode()
        assert p.mode == mode, f"need={need}"


def test_processor_without_ai_uses_deep_mode():
    p = pl.Processor(Config(), denoiser=None, log=lambda *_: None)
    for need, mode in ((12, "normal"), (17, "deep"), (9, "deep"), (7, "normal")):
        p.need = need
        p._update_mode()
        assert p.mode == mode, f"need={need}"


def test_processor_disables_slow_denoiser():
    logs = []
    cfg = Config(ai=True, ai_max_ms=1.0)
    p = pl.Processor(cfg, denoiser=_Echo(delay=0.005), log=logs.append)
    p.mode, p.need = "ai", 20.0
    frame = np.full((240, 240), 18, np.uint8)
    for _ in range(25):
        p.process(frame)
    assert p.ai_disabled and p.mode != "ai"
    assert any("yavas" in m for m in logs)


def test_processor_survives_denoiser_error():
    def boom(x):
        raise RuntimeError("model bozuk")
    p = pl.Processor(Config(ai=True), denoiser=boom, log=lambda *_: None)
    p.mode, p.need = "ai", 20.0
    idx = p.process(np.full((240, 240), 18, np.uint8))
    assert idx.shape == (240, 240) and p.ai_disabled


def test_processor_stats_use_circle_mask():
    # kose pikselleri (ekranda gorunmez) cok karanlik; siyah noktayi belirlememeli
    y = np.full((240, 240), 40, np.uint8)
    y[~pl.circle_mask()] = 0
    y[100:140, 100:140] = 60
    p = pl.Processor(Config(row_fix=False), log=lambda *_: None)
    for _ in range(40):
        p.process(y)
    assert p.black > 35                         # koseler (0) degil, gorunen alanin karanligi (40)


def test_processor_ai_off_by_default():
    p = pl.Processor(Config(), denoiser=_Echo(), log=lambda *_: None)
    p.need = 20.0
    p._update_mode()
    assert p.mode == "deep"                      # model guvenlik testlerini gecene kadar YZ kapali
