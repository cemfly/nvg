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


def _dark(rng):
    """karanlik kare: piksel gurultusu + satir kaymasi (14 Ara 2026 olcumlerine yakin, DN)"""
    return (rng.normal(0.5, 1.3, (240, 240)) + rng.normal(0, 0.15, (240, 1))).astype(np.float32)


def test_row_fix_small_lamp_does_not_blacken_its_rows():
    # 14 Ara 2026, gezi kaydi 010: kadrajin kenarindaki isik, satirlarinin tamamini 20 DN asagi cekiyordu
    y = _dark(np.random.default_rng(1))
    y[104:109, 205:235] += 180.0
    fixed = pl.row_fix(y)
    away = fixed[:, :200].mean(axis=1)
    assert abs(away[104:109].mean() - away[60:100].mean()) < 0.3
    assert np.abs(fixed - y).max() < 1.5


def test_row_fix_keeps_thin_horizontal_bar():
    y = _dark(np.random.default_rng(2))
    y[150:153] += 8.0                          # boydan boya ince korkuluk: gurultu degil
    fixed = pl.row_fix(y)
    assert fixed[150:153].mean() - fixed[130:145].mean() > 7.0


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
    cfg = Config(ai=True, ai_max_ms=1.0, ai_max_need=1e9)   # duz kare: derin moda gecmesin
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
    p = pl.Processor(Config(row_fix=False, local_contrast=False), log=lambda *_: None)
    for _ in range(40):
        p.process(y)
    assert p.black > 35                         # koseler (0) degil, gorunen alanin karanligi (40)


def test_processor_ai_off_by_default():
    p = pl.Processor(Config(), denoiser=_Echo(), log=lambda *_: None)
    p.need = 20.0
    p._update_mode()
    assert p.mode == "deep"                      # model guvenlik testlerini gecene kadar YZ kapali


def _scene(rng):
    return 16 + 30 * pl.box_blur(rng.uniform(0, 1, (300, 300)).astype(np.float32), 5)


def test_estimate_shift_recovers_motion_in_noise():
    rng = np.random.default_rng(3)
    big = _scene(rng)
    ref = big[20:260, 20:260] + rng.normal(0, 0.4, (240, 240))
    cur = big[15:255, 27:267] + rng.normal(0, 0.7, (240, 240))     # icerik (+5, -7) kayar
    d = pl.estimate_shift(ref.astype(np.float32), cur.astype(np.float32))
    assert d == (5, -7)
    moved = pl.shift_fill(big[20:260, 20:260], *d, cur)
    assert np.allclose(moved[5:, :-7], big[15:255, 27:267][5:, :-7])


def test_estimate_shift_ignores_pure_noise():
    rng = np.random.default_rng(4)
    for _ in range(20):
        a, b = rng.normal(17, 0.7, (2, 240, 240)).astype(np.float32)
        assert pl.estimate_shift(a, b) == (0, 0)


def test_local_contrast_boosts_target_not_noise():
    rng = np.random.default_rng(5)
    flat = 20 + rng.normal(0, 0.2, (240, 240)).astype(np.float32)
    assert pl.local_contrast(flat).std() < 1.25 * flat.std()
    t = flat.copy()
    t[100:106, 100:104] += 2.0
    c = lambda im: im[100:106, 100:104].mean() - im[90:98, 90:120].mean()
    assert c(pl.local_contrast(t)) > 1.5 * c(t)


def test_darkest_scenes_use_deep_mode_over_ai():
    """14 Ara olcumu: gereken germe ~60x'in ustunde klasik derin mod YZ'den iyi"""
    p = pl.Processor(Config(ai=True), lambda x: x[0, 1], log=lambda *_: None)
    seen = []
    for need in (5, 20, 59, 61, 50, 44, 5):
        p.need = need
        p._update_mode()
        seen.append(p.mode)
    assert seen == ["normal", "ai", "ai", "deep", "deep", "ai", "normal"]


def test_find_shift_tells_unsure_from_still():
    rng = np.random.default_rng(6)
    a, b = rng.normal(17, 0.7, (2, 240, 240)).astype(np.float32)
    assert pl.find_shift(a, b) is None
    im = _scene(rng)[:240, :240].astype(np.float32)
    assert pl.find_shift(im, im + rng.normal(0, 0.1, im.shape).astype(np.float32)) == (0, 0)


def test_motion_hysteresis():
    """60 px/s ustunde hareketli; 25 px/s altinda motion_hold kadar kalinca duragan; emin olunmayan kare durumu degistirmez"""
    m, dt = pl.Motion(Config(motion_hold=0.7)), 0.05
    assert not any(m.update((0, 1), dt) for _ in range(20))          # 20 px/s: el titremesi
    assert [m.update((0, 6), dt) for _ in range(4)][-1]              # 120 px/s
    assert all(m.update(None, dt) for _ in range(40))                # hizli donuste hizalama bulunamaz
    assert all(m.update((0, 2), dt) for _ in range(40))              # 40 px/s: arada kalir, titremez
    r = [m.update((0, 0), dt) for _ in range(40)]
    assert r[8] and not r[-1]


def test_moving_head_leaves_ai_mode():
    p = pl.Processor(Config(ai=True), _Echo(), log=lambda *_: None)
    seen = []
    for need, moving in ((30, False), (30, True), (30, False), (10, True), (6.5, True), (10, False)):
        p.need, p.motion.moving = need, moving
        p._update_mode()
        seen.append(p.mode)
    assert seen == ["ai", "deep", "ai", "deep", "normal", "ai"]


def test_fast_turn_drops_old_scene():
    """hizli donuste hizalama bulunamazsa eski sahne ekranda iz birakmasin"""
    rng = np.random.default_rng(7)
    left = {}
    for moving in (False, True):
        p = pl.Processor(Config(), log=lambda *_: None)
        p.process(rng.normal(17, 0.7, (240, 240)).astype(np.float32) + 10)     # eski, parlak sahne
        p.motion.moving = moving
        p.process(rng.normal(17, 0.7, (240, 240)).astype(np.float32))
        left[moving] = p.acc_slow.mean() - 17
    assert left[False] > 7 and left[True] < 4


def test_short_exposure_outlasts_motion():
    """kamera pozlamayi ~0.5 sn'de degistirebiliyor: etrafa bakarken her durusta geri donmesin"""
    m, dt = pl.Motion(Config()), 0.05
    assert not m.short
    for _ in range(5):
        m.update((0, 6), dt)
    assert m.moving and m.short
    for _ in range(30):                              # 1.5 sn duragan
        m.update((0, 0), dt)
    assert not m.moving and m.short
    for _ in range(50):                              # toplam 4 sn
        m.update((0, 0), dt)
    assert not m.short
