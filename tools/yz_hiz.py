#!/usr/bin/env python3
"""YZ hiz olcumu (Pi'de): ONNX Runtime 1-4 is parcacigi, numpy yedegi ve tam isleme hatti.

Kullanim (~/nvg klasorunde, nvg calisirken de olur ama sonuclar karisir; once durdur):
  python3 tools/yz_hiz.py                         # models/nvg_denoise.*
  python3 tools/yz_hiz.py models/w16.onnx models/w32.onnx
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nvg import ai as nai  # noqa: E402
from nvg import pipeline as pl  # noqa: E402
from nvg.config import Config  # noqa: E402


def bench(fn, x, n):
    for _ in range(3):
        fn(x)
    t0 = time.perf_counter()
    for _ in range(n):
        fn(x)
    return (time.perf_counter() - t0) / n * 1000


def main():
    root = Path(__file__).resolve().parent.parent
    models = [Path(p) for p in sys.argv[1:]] or [root / "models" / "nvg_denoise.onnx"]
    rng = np.random.default_rng(0)
    cur = rng.normal(18, 0.7, (240, 240)).astype(np.float32)
    acc = rng.normal(18, 0.4, (240, 240)).astype(np.float32)
    x = pl.make_input(cur, acc, acc, 16.0, 1 / 6, 0.7)
    for onnx in models:
        print(f"== {onnx.name}")
        try:
            for th in (1, 2, 3, 4):
                den = nai.OnnxDenoiser(onnx, th)
                print(f"  {den.name}, {th} is parcacigi: {bench(den, x, 30):6.1f} ms")
        except ImportError:
            print("  onnxruntime kurulu degil (tools/pi_kurulum.sh)")
        npz = onnx.with_suffix(".npz")
        if npz.exists():
            print(f"  numpy yedegi: {bench(nai.NumpyDenoiser(npz), x, 5):6.1f} ms")
    # tam hat: YZ modunda kare basina sure (LUT dahil, ekran haric). ai=True sart: varsayilan
    # kapali oldugu icin aksi halde Processor ilk karede YZ modundan cikar ve klasik modu olcer.
    cfg = Config(ai=True, ai_max_ms=float("inf"))   # yavas arka uc olcum ortasinda YZ'yi kapatmasin
    den = nai.load_denoiser(models[0], models[0].with_suffix(".npz"), cfg.ai_threads, log=lambda *_: None)
    if den is not None:
        p = pl.Processor(cfg, den, log=print)
        p.mode, p.need = "ai", 20.0
        frames = [rng.normal(18, 0.7, (240, 240)).clip(0, 255).astype(np.uint8) for _ in range(8)]
        for f in frames:
            p.process(f)
        t0 = time.perf_counter()
        for i in range(40):
            p.process(frames[i % 8])
        print(f"tam hat (YZ modu, {den.name}): {(time.perf_counter() - t0) / 40 * 1000:.1f} ms/kare "
              f"| 15 FPS butcesi 66 ms")


if __name__ == "__main__":
    main()
