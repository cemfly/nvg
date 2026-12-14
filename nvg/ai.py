"""YZ gurultu temizleyici, calisma ani: ayni model ONNX Runtime ya da numpy ile.

Girdi (1,4,H,W): o anki kare, hizli EMA, yavas EMA, gurultu haritasi (nvg.pipeline.make_input).
Model cekirdegi yarim cozunurlukte calisir: (1,16,h,w) -> (1,8,h,w) (4 kanal duzeltme r, 4 kanal
karisim logiti). Cikti = taban + sinir * tanh(r / sinir); taban = yavas + w * (hizli - yavas),
sinir = R_CLIP * gurultu * (tabanin beklenen gurultu orani). PixelUnshuffle/PixelShuffle ve bu
birlestirme burada numpy ile yapilir, egitimdeki ai/model.py NvgDenoiser.forward ile birebir ayni.
"""
import json
import sys
from pathlib import Path

import numpy as np

from nvg import pipeline as pl


def _import_onnxruntime():
    """onnxruntime'i sistemde, yoksa projenin .venv'inde arar (tools/pi_kurulum.sh oraya kurar).
    .venv yolu sona eklenir: sistemdeki numpy/picamera2 golgelenmez."""
    try:
        import onnxruntime
        return onnxruntime
    except ImportError:
        pass
    venv_lib = Path(__file__).resolve().parent.parent / ".venv" / "lib"
    for sp in sorted(venv_lib.glob("python3*/site-packages")):
        if str(sp) not in sys.path:
            sys.path.append(str(sp))
    import onnxruntime                     # yine yoksa ImportError: cagiran numpy'ye duser
    return onnxruntime


def pixel_unshuffle(x, r=2):
    """(C,H,W) -> (C*r*r, H/r, W/r); torch.nn.PixelUnshuffle ile ayni kanal sirasi"""
    c, h, w = x.shape
    return x.reshape(c, h // r, r, w // r, r).transpose(0, 2, 4, 1, 3).reshape(c * r * r, h // r, w // r)


def pixel_shuffle(x, r=2):
    """(C*r*r,H,W) -> (C, H*r, W*r); torch.nn.PixelShuffle ile ayni"""
    c4, h, w = x.shape
    c = c4 // (r * r)
    return x.reshape(c, r, r, h, w).transpose(0, 3, 1, 4, 2).reshape(c, h * r, w * r)


class _Denoiser:
    name = "?"

    def __call__(self, x):
        """x: (1,4,H,W) normalize girdi -> (H,W) normalize temiz tahmin"""
        z = np.ascontiguousarray(pixel_unshuffle(x[0])[None], np.float32)
        o = self._core(z)[0]
        r = pixel_shuffle(o[:4])[0]
        w = 1.0 / (1.0 + np.exp(-np.clip(pixel_shuffle(o[4:])[0], -30.0, 30.0)))
        fast, slow, sig = x[0, 1], x[0, 2], x[0, 3]
        base = slow + w * (fast - slow)
        bound = pl.R_CLIP * sig * (pl.SIG_SLOW + (pl.SIG_FAST - pl.SIG_SLOW) * w) + 1e-4
        return base + bound * np.tanh(r / bound)       # sinirli duzeltme (ai/model.py ile ayni)

    def _core(self, z):
        raise NotImplementedError


def onnx_session(path, threads=3):
    ort = _import_onnxruntime()
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # kareler arasinda is parcaciklari bosta donmesin: Pi 4'te CPU %277 -> pil ve isi icin kritik
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


class OnnxDenoiser(_Denoiser):
    def __init__(self, path, threads=3):
        self.sess = onnx_session(path, threads)
        self.inp = self.sess.get_inputs()[0].name
        self.name = f"onnxruntime {_import_onnxruntime().__version__}"

    def _core(self, z):
        return self.sess.run(None, {self.inp: z})[0]


def _conv1x1(x, w, b):
    c, h, ww = x.shape
    co = w.shape[0]
    return (w.reshape(co, c) @ x.reshape(c, h * ww) + b[:, None]).reshape(co, h, ww)


def _dw3x3(x, w, b, d):
    """derinlemesine 3x3, genisleme d, sifir dolgu (torch Conv2d groups=C ile ayni)"""
    c, h, ww = x.shape
    p = np.pad(x, ((0, 0), (d, d), (d, d)))
    out = np.empty_like(x)
    out[:] = b[:, None, None]
    for ky in range(3):
        for kx in range(3):
            out += w[:, 0, ky, kx][:, None, None] * p[:, ky * d:ky * d + h, kx * d:kx * d + ww]
    return out


class NumpyDenoiser(_Denoiser):
    """onnxruntime yoksa ayni modeli numpy ile hesaplar (yavas ama birebir)"""

    def __init__(self, npz_path):
        d = np.load(npz_path)
        self.meta = json.loads(str(d["meta"]))
        self.w = {k: d[k].astype(np.float32) for k in d.files if k != "meta"}
        self.name = "numpy"

    def _core(self, z):
        w = self.w
        x = np.maximum(_conv1x1(z[0], w["inp.weight"], w["inp.bias"]), 0)
        for i, dil in enumerate(self.meta["dilations"]):
            t = np.maximum(_dw3x3(x, w[f"blocks.{i}.dw.weight"], w[f"blocks.{i}.dw.bias"], dil), 0)
            x = x + _conv1x1(t, w[f"blocks.{i}.pw.weight"], w[f"blocks.{i}.pw.bias"])
        return _conv1x1(x, w["out.weight"], w["out.bias"])[None]


def load_denoiser(onnx_path, npz_path, threads=3, log=print, size=240):
    """once ONNX Runtime, olmazsa numpy; ikisi de olmazsa None (klasik mod).
    Yuklenen model sifir girdiyle bir kez calistirilir: bozuk dosya acilista yakalanir."""
    candidates = []
    if Path(onnx_path).exists():
        candidates.append(("onnx", lambda: OnnxDenoiser(onnx_path, threads)))
    if Path(npz_path).exists():
        candidates.append(("numpy", lambda: NumpyDenoiser(npz_path)))
    for kind, make in candidates:
        try:
            d = make()
            out = d(np.zeros((1, 4, size, size), np.float32))
            if out.shape != (size, size) or not np.isfinite(out).all():
                raise ValueError(f"beklenmeyen cikti {out.shape}")
            log(f"YZ yuklendi: {d.name}")
            return d
        except ImportError:
            log("YZ: onnxruntime kurulu degil, numpy denenecek")
        except Exception as e:
            log(f"YZ: {kind} modeli yuklenemedi ({e})")
    log("YZ: kullanilabilir model yok, klasik mod")
    return None
