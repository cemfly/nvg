"""hafizali modelin Processor'a baglanmasi: acilma, dusus, yedege gecis"""
import time

import numpy as np

from nvg import memory as M
from nvg import pipeline as pl
from nvg import raw
from nvg.config import Config


def _core(x):
    o = np.zeros((1, 16) + x.shape[2:], np.float32)
    o[:, :4] = -2.0
    return o


def _dark(rng, scene):
    return raw.tone(scene + rng.normal(0, 1.3, scene.shape)).astype(np.float32)


def _scene():
    s = np.full((240, 240), 1.0)
    s[80:160, 80:160] = 12.0
    return s


def test_tone_round_trip():
    s = np.linspace(-5, 3000, 57600).reshape(240, 240)
    assert np.allclose(raw.from_tone(raw.tone(s).astype(np.float32)), s, atol=0.05, rtol=1e-4)
    sums = np.full((240, 240), 300 * 36, np.uint32)
    assert np.allclose(raw.tone(300 - raw.DARK), raw.to_y(sums), atol=1e-3)


def test_memory_mode_in_dark_and_cleaner_than_classic():
    rng, s = np.random.default_rng(0), _scene()
    p = pl.Processor(Config(memory=True, local_contrast=False, dither=False), log=lambda *_: None, memory=M.MemoryDenoiser(_core))
    q = pl.Processor(Config(local_contrast=False, dither=False, deep_dark=False), log=lambda *_: None)
    for _ in range(50):
        y = _dark(rng, s)
        a, b = p.process(y), q.process(y)
    assert p.mode == "memory"
    assert a[90:150, 90:150].std() < b[90:150, 90:150].std()


def test_memory_off_in_light():
    p = pl.Processor(Config(memory=True), log=lambda *_: None, memory=M.MemoryDenoiser(_core))
    y = np.tile(np.linspace(16, 235, 240, dtype=np.float32), (240, 1))
    for _ in range(12):
        p.process(y)
    assert p.mode == "normal"


def test_memory_failure_falls_back_and_picture_continues():
    logs, calls = [], [0]

    def broken(x):
        calls[0] += 1
        if calls[0] > 5:
            raise RuntimeError("NCS2 cekildi")
        return _core(x)
    rng, s = np.random.default_rng(1), _scene()
    p = pl.Processor(Config(memory=True), log=logs.append, memory=M.MemoryDenoiser(broken))
    for _ in range(40):
        idx = p.process(_dark(rng, s))
    assert p.mode == "deep" and calls[0] == 6 and any("NCS2 cekildi" in m for m in logs)
    assert idx.shape == (240, 240)


def test_guarded_core_times_out_then_uses_spare():
    """USB takilirsa goruntu donmasin: sure asilinca yedege gecer, takilan cagriyi bir daha denemez"""
    logs = []

    def hang(x):
        time.sleep(0.5)
        return _core(x)
    g = M.Guarded([("NCS2", hang), ("islemci", _core)], timeout=0.05, log=logs.append)
    x = np.zeros((1, 24, 120, 120), np.float32)
    t = time.perf_counter()
    assert np.array_equal(g(x), _core(x)) and time.perf_counter() - t < 0.3
    assert g.name == "islemci" and len(logs) == 1


def _wait(cond, sec=3.0):
    t = time.perf_counter()
    while not cond() and time.perf_counter() - t < sec:
        time.sleep(0.002)
    return cond()


def test_worker_keeps_display_fast_and_follows_head():
    """YZ 60 ms surse de ekran beklemez; hazir temiz goruntu kafanin son konumuna kaydirilir"""
    rng = np.random.default_rng(2)
    big = 40 * pl.box_blur(rng.random((300, 300)).astype(np.float32), 5)

    def slow(x):
        time.sleep(0.06)
        return _core(x)
    w = M.Worker(M.MemoryDenoiser(slow), Config(), pl.Motion(Config()))
    n = lambda: rng.normal(0, 1.3, (240, 240)).astype(np.float32)           # noqa: E731
    at = lambda dx: big[30:270, 30 - dx:270 - dx]                           # noqa: E731
    try:
        w.show(at(0) + n(), 0.05, 1.0)
        assert _wait(lambda: w.done >= 1)
        for _ in range(12):
            w.show(at(0) + n(), 0.05, 1.0)
            _wait(lambda: w.idle)
        t = time.perf_counter()
        out = w.show(at(9) + n(), 0.05, 1.0)                                # kafa 9 piksel dondu
        assert time.perf_counter() - t < 0.05
        assert np.abs(out - at(9))[20:-20, 20:-20].std() < 0.7              # tek kare gurultusu 1.3
    finally:
        w.close()


def test_worker_error_reaches_main_loop():
    def broken(x):
        raise RuntimeError("koptu")
    w = M.Worker(M.MemoryDenoiser(broken), Config(), pl.Motion(Config()))
    w.show(np.ones((240, 240), np.float32), 0.05, 1.0)
    assert _wait(lambda: w.error is not None)
    try:
        w.show(np.ones((240, 240), np.float32), 0.05, 1.0)
        raise AssertionError("hata iletilmedi")
    except RuntimeError as e:
        assert "koptu" in str(e)


def test_late_ncs2_takes_over_and_is_closed():
    """NCS2 gec hazir olursa (sifirlanma ~12 sn) goruntu islemciyle baslar, sonra NCS2 devralir"""
    tries, closed = [0], []

    class Stick:
        def __call__(self, x):
            return _core(x) + 1

        def close(self):
            closed.append(1)

    def make():
        tries[0] += 1
        if tries[0] < 3:
            raise RuntimeError("takili degil")
        return Stick()
    logs = []
    g = M.Guarded([("islemci", _core)], log=logs.append)
    g.adopt("NCS2", make, every=0.01)
    x = np.zeros((1, 24, 120, 120), np.float32)
    assert np.array_equal(g(x), _core(x)) or g.name == "NCS2"
    assert _wait(lambda: g.name == "NCS2") and np.array_equal(g(x), _core(x) + 1)
    assert sum("takili degil" in m for m in logs) == 1                      # her denemede yazmaz
    g.close()
    assert closed == [1]


def test_dark_map_is_removed_also_in_short_exposure(tmp_path):
    """sabit desen isaretle birlikte c katla carpilir (kisa pozlama telafisi), harita da oyle cikarilmali"""
    rng = np.random.default_rng(3)
    dark = rng.normal(0, 2.0, (240, 240)).astype(np.float32)
    np.savez(tmp_path / "k.npz", dn=dark)
    seen = []

    class Spy(M.MemoryDenoiser):
        def step(self, s, shift=(0, 0), c=1.0):
            seen.append(s)
            return super().step(s, shift, c)
    for scale in (1.0, 2.0):
        cfg = Config(memory=True, dark_map=str(tmp_path / "k.npz"))
        p = pl.Processor(cfg, log=lambda *_: None, memory=Spy(_core))
        p.mode = "memory"
        p.process(raw.tone(10.0 + scale * dark).astype(np.float32), scale=scale)
        assert np.abs(seen[-1] - 10.0).max() < 0.3


def test_missing_or_broken_dark_map_is_ignored(tmp_path):
    logs = []
    (tmp_path / "bozuk.npz").write_bytes(b"x")
    for f in ("yok.npz", "bozuk.npz"):
        p = pl.Processor(Config(memory=True, dark_map=str(tmp_path / f)), log=logs.append, memory=M.MemoryDenoiser(_core))
        assert p.dark is None
    assert any("karanlik haritasi" in m for m in logs)
