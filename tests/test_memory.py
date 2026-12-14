import numpy as np
import pytest

from nvg import memory as M


def _core(w_logit, r=0.0):
    def f(x):
        o = np.zeros((1, 16) + x.shape[2:], np.float32)
        o[:, :4], o[:, 4:8] = w_logit, r
        return o
    return f


def _noisy(rng, s, c=1.0):
    return s + c * rng.normal(0, np.sqrt(M.SHOT * np.maximum(s / c, 0) + M.READ ** 2), s.shape)


@pytest.mark.parametrize("level,c", [(0, 1), (5, 1), (100, 1), (2000, 1), (5, 2), (100, 2)])
def test_vst_makes_noise_unit_and_inverts(level, c):
    s = np.full((240, 240), float(level))
    assert np.allclose(M.unvst(M.vst(s, c), c), s, atol=1e-3)
    assert M.vst(_noisy(np.random.default_rng(0), s, c), c).std() == pytest.approx(1, abs=0.06)


def test_variance_is_tracked_exactly():
    rng = np.random.default_rng(1)
    d = M.MemoryDenoiser(_core(-1.0))
    s = np.full((240, 240), 4.0)
    for _ in range(12):
        d.step(_noisy(rng, s))
    assert d.mem.std() == pytest.approx(np.sqrt(d.var.mean()), rel=0.05) and d.mem.std() < 0.5


def test_model_cannot_write_into_memory_or_exceed_bound():
    """r ne derse desin: hafiza ayni kalir, goruntu hafizadan en fazla R * beklenen gurultu sapar"""
    out = {}
    for r in (0.0, 50.0):
        rng, d = np.random.default_rng(2), M.MemoryDenoiser(_core(-1.0, r))
        for _ in range(8):
            o = d.step(_noisy(rng, np.full((240, 240), 4.0)))
        out[r] = d.mem.copy()
        assert np.abs(M.vst(o) - d.mem).max() <= M.R_MAX * np.sqrt(d.var).max() + 1e-3
    assert np.array_equal(out[0.0], out[50.0])


def test_memory_follows_head_and_resets_when_lost():
    rng = np.random.default_rng(3)
    big = 20 * rng.random((300, 300))
    d = M.MemoryDenoiser(_core(-6.0))                               # neredeyse hep hafiza
    d.step(big[20:260, 20:260])
    d.step(big[15:255, 27:267], (5, -7))
    assert np.allclose(M.unvst(d.mem)[5:, :-7], big[15:255, 27:267][5:, :-7], atol=0.05)
    d.step(np.zeros((240, 240)), None)
    assert np.allclose(M.unvst(d.mem), 0, atol=1e-3) and (d.var > 0.9).all()


def test_exposure_change_keeps_memory():
    rng = np.random.default_rng(4)
    s = np.full((240, 240), 6.0)
    d = M.MemoryDenoiser(_core(-1.0))
    for _ in range(12):
        d.step(_noisy(rng, s))
    d.step(_noisy(rng, s, 2.0), (0, 0), 2.0)
    assert M.unvst(d.mem, 2.0).mean() == pytest.approx(6, abs=0.1)
    assert d.mem.std() == pytest.approx(np.sqrt(d.var.mean()), rel=0.1)


def test_torch_and_runtime_match():
    torch = pytest.importorskip("torch")
    from ai import memory_model as T
    torch.manual_seed(0)
    core = T.Core(*T.SIZES["98"])
    torch.nn.init.normal_(core.out.weight, 0, 0.05)
    rng = np.random.default_rng(5)
    d = M.MemoryDenoiser(lambda x: core(torch.from_numpy(x)).detach().numpy())
    t = lambda a: torch.from_numpy(np.float32(a))[None, None]       # noqa: E731
    mem = None
    for _ in range(5):
        s = _noisy(rng, 30 * np.ones((240, 240)))
        o = d.step(s)
        cur = T.vst(t(s), 1.0)
        if mem is None:
            mem, var, hid = cur, torch.ones_like(cur), torch.zeros(1, 2, 240, 240)
        out, mem, var, hid = T.step(core, cur, mem, var, hid)
    assert np.allclose(T.unvst(out, 1.0).detach().numpy()[0, 0], o, atol=2e-2)
    assert np.allclose(var.detach().numpy()[0, 0], d.var, atol=1e-4)


def test_tracker_finds_shift_and_stays_still_on_flat_dark():
    rng = np.random.default_rng(6)
    from nvg import pipeline as pl
    big = 60 * pl.box_blur(rng.random((300, 300)).astype(np.float32), 5)
    n = lambda k: k * rng.normal(0, 1, (240, 240)).astype(np.float32)        # noqa: E731
    t = M.Tracker()
    assert t.find(big[20:260, 20:260] + n(.3), big[15:255, 27:267] + n(1)) == (5, -7)
    t = M.Tracker()
    flat = [t.find(n(.3), n(1)) for _ in range(40)]
    assert None not in flat and sum(f != (0, 0) for f in flat) <= 4          # dururken emin degilse hafiza kalir


def test_tracker_reports_lost_only_while_turning():
    rng = np.random.default_rng(7)
    t = M.Tracker()
    t.last = (0, 9)
    n = lambda: rng.normal(0, 1, (240, 240)).astype(np.float32)              # noqa: E731
    got = [t.find(n(), n()) for _ in range(8)]
    assert got[0] is None and got[-1] == (0, 0)                              # once kayip, sonra duragan sayilir
