#!/usr/bin/env python3
"""0.6 hattinin hizi ve dogrulugu, kamera ve ekran olmadan (Pi'de ya da PC'de).

  python3 tools/cekirdek_hiz.py            (goruntu programi kapaliyken; calisiyorsa sureler sisirilir)
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nvg import core as C  # noqa: E402
from nvg import raw, tone, track  # noqa: E402
from nvg.config import Config  # noqa: E402
from nvg.pipeline import box_blur, row_fix  # noqa: E402


def scene(n=420):
    rng = np.random.default_rng(5)
    t = box_blur(np.float32(rng.normal(0, 1, (n, n))), 7) * 14 + box_blur(np.float32(rng.normal(0, 1, (n, n))), 21) * 60
    return np.float32(np.maximum(t + 8 + 8 * (np.add.outer(np.arange(n) // 37, np.arange(n) // 29) % 2), 0))


def frames(count, v=1.7):
    rng, big = np.random.default_rng(0), scene()
    k, r = C.noise()
    for i in range(count):
        x = v * (i % 60)
        s = track.resample(big[60:324, 60 + int(x):324 + int(x)], .3, x % 1)[12:252, 12:252]
        yield np.float32(s + rng.normal(0, 1, s.shape) * np.sqrt(k * np.maximum(s, 0) + r * r))


def ms(fn, n=40, warm=5):
    t = []
    for i in range(n + warm):
        a = time.perf_counter()
        fn()
        if i >= warm:
            t.append((time.perf_counter() - a) * 1000)
    return float(np.median(t)), float(np.percentile(t, 95))


def main():
    cfg = Config()
    table, (k, r) = C.load_table(cfg.path(cfg.core_table)), C.noise()
    fr = list(frames(60))
    t = time.perf_counter()
    try:
        from nvg import fast
        fast.load()
    except Exception as e:
        print(f"C DERLENEMEDI: {e}\nHat numpy ile calisir ama gercek zamana yetismez. gcc var mi?  sudo apt install gcc")
        return 1
    print(f"C hazir ({time.perf_counter() - t:.1f} sn)")
    a, b, worst = C.Core(table), fast.FastCore(table), 0.0
    for s in fr[:8]:
        worst = max(worst, float(np.percentile(np.abs(a.step(s) - b.step(s)), 99.5)))
    print(f"C ile numpy farki: {worst:.3f} DN {'(ayni)' if worst < .2 else '(FARKLI, kullanma!)'}")
    it = iter(np.resize(np.arange(60), 100000))
    total = {}
    if raw.load_native(lambda m: print(m)):
        big = np.random.default_rng(1).integers(240, 400, (1520, 2028), dtype=np.uint16)
        total["6x6 toplama"] = ms(lambda: raw.linear_dn(raw.bin6(big)))
    total["satir duzeltme"] = ms(lambda: fast.row_fix(fr[0]))
    lib, T, d, sg = fast.load(), fast.FastTone(), tone.dither(), np.full((240, 240), .13, np.float32)
    for th in (1, 2, 4, 3):                                       # son kalan: asagidaki toplamda kullanilan
        if lib.nvg_threads(th) != th:
            print("  OpenMP yok: C yolu tek cekirdek (gcc'nin libgomp'u eksik olabilir)") if th == 2 else None
            continue
        core = fast.FastCore(table)
        a = total["cekirdek (izleyici dahil)"] = ms(lambda: core.step(fr[next(it)]))
        clean = core.step(fr[0])
        b = total["ton"] = ms(lambda: T.index(clean, k, r, sg, d))
        print(f"  C yolu, {th} cekirdek: cekirdek {a[0]:.1f} ms, ton {b[0]:.1f} ms")
    for n, (m, p) in total.items():
        print(f"  {n:28} {m:6.1f} ms   (%95: {p:.1f})")
    base = sum(m for m, _ in total.values())
    print(f"AGSIZ TOPLAM {base:.1f} ms -> {'20 FPS sigar' if base < 45 else '15 FPS sigar' if base < 60 else 'YAVAS'}")
    path = cfg.path(cfg.core_net)
    if not path.exists():
        print(f"ag yok: {path}")
        return 0
    try:
        from nvg.ai import onnx_session
        x = np.random.default_rng(2).normal(0, 1, (1, 32, 120, 120)).astype(np.float32)
        for th in (1, 2, 3, 4):
            s = onnx_session(path, th)
            name = s.get_inputs()[0].name
            m, p = ms(lambda: s.run(None, {name: x}))
            print(f"  ag, {th} is parcacigi            {m:6.1f} ms   (%95: {p:.1f})   toplam {base + m:.0f} ms -> en cok {1000 / (base + m + 3):.0f} FPS")
    except Exception as e:
        print(f"ag calistirilamadi: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
