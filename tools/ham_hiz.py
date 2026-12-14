"""Pi'de ham okuma denetimi: C ile numpy ayni sonucu veriyor mu, kac ms suruyor. Kamera gerekmez."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nvg import raw


def ms(fn, n=20):
    fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) * 1000 / n


f = np.random.default_rng(0).integers(0, 4096, (1520, 2032)).astype(np.uint16)
ref = raw.bin6_numpy(f)
print(f"numpy toplama {ms(lambda: raw.bin6_numpy(f), 5):.1f} ms")
if raw.load_native():
    same = np.array_equal(raw.bin6(f), ref)
    print(f"C toplama {ms(lambda: raw.bin6(f)):.1f} ms, numpy ile ayni: {same}")
    if not same:
        sys.exit(1)
print(f"ton tablosu {ms(lambda: raw.to_y(ref)):.1f} ms")
