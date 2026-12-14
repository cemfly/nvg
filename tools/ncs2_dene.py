#!/usr/bin/env python3
"""NCS2 denemesi: OpenVINO 2022.3.2'yi Docker ve Python paketi olmadan, C arayuzuyle (ctypes) acar,
modeli NCS2'de (MYRIAD) calistirip suresini ve sonucunun onnxruntime ile ayni olup olmadigini yazar.

  LD_LIBRARY_PATH=~/ncs2/lib python3 tools/ncs2_dene.py [model.onnx ...] [--cpu]      kitaplik: ~/ncs2/lib
USB izni yoksa NCS2 listede gorunur ama acilamaz; udev kurali ~/ncs2/97-myriad-usbboot.rules (sudo ister).
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nvg.ncs2 import OpenVino, reset_stick  # noqa: E402

LIB = Path.home() / "ncs2" / "lib"


def test(ov, devs, path, ort):
    s = ort.InferenceSession(str(path))
    shape = [d if isinstance(d, int) else 1 for d in s.get_inputs()[0].shape]
    x = np.random.default_rng(0).uniform(0, 1, shape).astype(np.float32)
    ref = s.run(None, {s.get_inputs()[0].name: x})[0].ravel()
    print(f"model {path.name}, girdi {shape}", flush=True)
    for dev in devs:
        t = time.perf_counter()
        try:
            run, output, free = ov.load(path, dev, x)
        except RuntimeError as e:
            print(f"  {dev}: acilamadi ({e})", flush=True)
            continue
        t_load = time.perf_counter() - t
        ms, cpu = [], time.process_time()
        for _ in range(100):
            t = time.perf_counter()
            run()
            ms.append((time.perf_counter() - t) * 1000)
        cpu = (time.process_time() - cpu) * 10             # ms / kare
        err = output(ref.size) - ref
        print(f"  {dev}: {np.median(ms[10:]):.1f} ms (p95 {np.percentile(ms[10:], 95):.1f}), islemci {cpu:.1f} ms/kare, "
              f"yukleme {t_load:.1f} sn, goreli hata %{100 * err.std() / ref.std():.2f}", flush=True)
        free()


def main():
    paths = [Path(a) for a in sys.argv[1:] if not a.startswith("--")] or [ROOT / "models" / "nvg_denoise.onnx"]
    reset_stick()
    ov = OpenVino(LIB)
    found = ov.devices()
    print("cihazlar:", found)
    if "MYRIAD" not in found:
        print("NCS2 yok: takili mi, USB izni verildi mi (~/ncs2/97-myriad-usbboot.rules)?")
    from nvg import ai
    ai.load_denoiser(str(paths[0]), "", 3, log=lambda *_: None)    # onnxruntime'i .venv'den yola ekler
    import onnxruntime as ort
    devs = [d for d in ("CPU", "MYRIAD") if d in found and (d != "CPU" or "--cpu" in sys.argv)]
    for p in paths:
        test(ov, devs, p, ort)
    ov.l.ov_core_free(ov.core)
    sys.stdout.flush()
    os._exit(0)                                          # libusb cikista cokuyor; temizlik yukarida yapildi


if __name__ == "__main__":
    main()
