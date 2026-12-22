"""Cekirdegin kararini duzelten kucuk ag (nvg/core.py). Girdi 8 duzlem, yarim cozunurlukte 32 kanal; cikti
kapi (dg), hafizaya kabul (ds), uzamsal duzeltme (dr) ve 2 gizli duzlem. Sifir cikti = cekirdegin kendisi."""
import numpy as np

from nvg.core import HID, PERSIST
from nvg.memory import local_mean, shuffle, unshuffle
from nvg.pipeline import box_blur

IN, OUT = 6 + HID, 3 + HID
DEAD, LEAK = 0.3, 0.02        # kapi ve kabul: agin zayif "belki"leri sayilmaz, yoksa duran karanlikta gurultu sizar


def crisp(x):
    """olu bolgeli karar: |x| < DEAD neredeyse 0, ustu 1'e kadar dogrusal (LEAK yalniz egitimde egim kalsin diye)"""
    return np.sign(x) * np.maximum(np.abs(x) - DEAD, 0) / (1 - DEAD) + LEAK * x


def planes(cur, mem, var, g0, hold, hid):
    m = local_mean(mem)
    x = np.empty((IN,) + cur.shape, np.float32)
    x[0] = np.clip((cur - m) * .25, -8, 8)
    x[1] = np.clip((mem - m) * .25, -8, 8)
    x[2] = np.clip(box_blur(cur - mem, 3) / np.sqrt(var + 1), -8, 8)
    x[3] = np.sqrt(var)
    x[4], x[5] = g0, hold / PERSIST
    x[6:] = hid
    return x


class Net:
    """core: (1, 4*IN, H/2, W/2) -> (1, 4*OUT, H/2, W/2), tanh uygulanmis"""

    def __init__(self, core):
        self.core = core

    def __call__(self, cur, mem, var, g0, hold, hid):
        o = shuffle(self.core(unshuffle(planes(cur, mem, var, g0, hold, hid))))
        return crisp(o[0]), crisp(o[1]), o[2], o[3:]
