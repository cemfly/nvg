"""Cekirdegin kararini duzelten kucuk ag (nvg/core.py). Girdi 8 duzlem, yarim cozunurlukte 32 kanal; cikti
kapi (dg), hafizaya kabul (ds), uzamsal duzeltme (dr) ve 2 gizli duzlem. Sifir cikti = cekirdegin kendisi."""
import numpy as np

from nvg.core import HID, PERSIST
from nvg.memory import local_mean, shuffle, unshuffle
from nvg.pipeline import box_blur

IN, OUT = 6 + HID, 3 + HID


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
    """core: (1, 4*IN, H/2, W/2) -> (1, 4*OUT, H/2, W/2)"""

    def __init__(self, core):
        self.core = core

    def __call__(self, cur, mem, var, g0, hold, hid):
        o = np.tanh(shuffle(self.core(unshuffle(planes(cur, mem, var, g0, hold, hid)))))
        return o[0], o[1], o[2], o[3:]
