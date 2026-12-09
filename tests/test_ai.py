import numpy as np
import pytest

from nvg import ai as nai
from nvg import pipeline as pl


def test_pixel_shuffle_roundtrip():
    x = np.random.default_rng(0).normal(size=(4, 240, 240)).astype(np.float32)
    z = nai.pixel_unshuffle(x)
    assert z.shape == (16, 120, 120)
    assert np.array_equal(nai.pixel_shuffle(z), x)


class _HugeResidual(nai._Denoiser):
    """cekirdek cok buyuk duzeltme istiyor (ornegin kucuk bir hedefi silmek icin)"""
    def _core(self, z):
        o = np.zeros((1, 8) + z.shape[2:], np.float32)
        o[:, :4] = -100.0                      # r: asagi dogru cok buyuk
        return o                               # w logiti 0 -> w = 0.5


def test_residual_is_bounded_by_noise():
    rng = np.random.default_rng(5)
    fast = rng.uniform(0, 1, (240, 240)).astype(np.float32)
    slow = rng.uniform(0, 1, (240, 240)).astype(np.float32)
    sig = 0.1
    x = np.stack([fast, fast, slow, np.full_like(fast, sig)])[None]
    out = _HugeResidual()(x)
    base = slow + 0.5 * (fast - slow)
    bound = pl.R_CLIP * sig * (pl.SIG_SLOW + 0.5 * (pl.SIG_FAST - pl.SIG_SLOW))
    assert np.abs(out - base).max() <= bound + 1e-3     # model gurultunun ~2 katindan fazlasini silemez
    assert np.abs(out - base).min() >= 0.99 * bound     # ama o kadarini yapabiliyor


def test_load_denoiser_missing_model_returns_none(tmp_path):
    logs = []
    d = nai.load_denoiser(tmp_path / "yok.onnx", tmp_path / "yok.npz", log=logs.append)
    assert d is None
    assert any("klasik" in m for m in logs)


def test_load_denoiser_corrupt_onnx_falls_back(tmp_path):
    bad = tmp_path / "bozuk.onnx"
    bad.write_bytes(b"bu bir model degil")
    logs = []
    assert nai.load_denoiser(bad, tmp_path / "yok.npz", log=logs.append) is None
    assert any("yuklenemedi" in m or "kurulu degil" in m for m in logs)


torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    from ai.model import NvgDenoiser, export
    torch.manual_seed(0)
    m = NvgDenoiser(width=16, dilations=(1, 2))
    for p in m.parameters():                 # sifir baslangic yerine rastgele: gercek bir karsilastirma
        torch.nn.init.normal_(p, 0, 0.2)
    d = tmp_path_factory.mktemp("model")
    export(m, d / "m.onnx", d / "m.npz")
    u = lambda seed: np.random.default_rng(seed).uniform(16, 30, (240, 240)).astype(np.float32)
    x = pl.make_input(u(1), u(2), u(3), 16.0, 1 / 14, 0.6)
    with torch.no_grad():
        ref = m(torch.from_numpy(x))[0, 0].numpy()
    return d, x, ref


def test_numpy_matches_torch(exported):
    d, x, ref = exported
    out = nai.NumpyDenoiser(d / "m.npz")(x)
    assert np.abs(out - ref).max() < 1e-4


def test_onnx_matches_torch(exported):
    pytest.importorskip("onnxruntime")
    d, x, ref = exported
    out = nai.OnnxDenoiser(d / "m.onnx", threads=2)(x)
    assert np.abs(out - ref).max() < 1e-4


def test_load_denoiser_prefers_onnx(exported):
    pytest.importorskip("onnxruntime")
    d, _, _ = exported
    den = nai.load_denoiser(d / "m.onnx", d / "m.npz", log=lambda *_: None)
    assert isinstance(den, nai.OnnxDenoiser)
