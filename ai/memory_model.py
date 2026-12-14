"""Hafizali model (torch): nvg/memory.py'nin egitilebilir esi. Tam 3x3 evrisim: Pi 4 ve NCS2'de
parametre basina ayrik evrisimden cok daha hizli (14 Ara 2026 olcumu)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from nvg import memory as M

SIZES = {"98": (24, 64, 2), "294": (32, 96, 3)}        # ad: (yarim olcek kanal, ceyrek olcek kanal, orta katman)


class Core(nn.Module):
    def __init__(self, c1, c2, n2):
        super().__init__()
        conv = lambda c: nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.ReLU())       # noqa: E731
        self.inp = nn.Conv2d(4 * M.PLANES, c1, 1)
        self.enc = conv(c1)
        self.down = nn.Conv2d(c1, c2, 2, stride=2)
        self.mid = nn.Sequential(nn.ReLU(), *[conv(c2) for _ in range(n2)])
        self.up = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec = conv(c1)
        self.out = nn.Conv2d(c1, 4 * (2 + M.HIDDEN), 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.out.bias.data[:4] = -1.5                  # baslangic: w ~ 0.2 (yavas ortalama)

    def forward(self, x):
        a = self.enc(self.inp(x))
        return self.out(self.dec(a + self.up(self.mid(self.down(a)))))


def vst(s, c):
    k = M.SHOT * c
    return 2 / k * torch.sqrt(torch.clamp(k * s + (M.READ * c) ** 2, min=1e-6))


def unvst(v, c):
    k = M.SHOT * c
    return ((0.5 * k * v.clamp(min=0)) ** 2 - (M.READ * c) ** 2) / k


def make_planes(cur, mem, var, hid):
    m = F.interpolate(F.avg_pool2d(mem, 8), scale_factor=8, mode="bilinear", align_corners=False)
    z = F.avg_pool2d(F.pad(cur - mem, (1, 1, 1, 1), mode="replicate"), 3, 1) / torch.sqrt(var + 1)
    return torch.cat([((cur - m) / 4).clamp(-8, 8), ((mem - m) / 4).clamp(-8, 8), z.clamp(-8, 8), var.sqrt(), hid], 1)


def step(core, cur, mem, var, hid):
    """hizalanmis hafiza + yeni kare (VST birimi) -> goruntu, yeni hafiza, varyans, gizli"""
    o = F.pixel_shuffle(core(F.pixel_unshuffle(make_planes(cur, mem, var, hid), 2)), 2)
    w = M.W_MIN + (1 - M.W_MIN) * torch.sigmoid(o[:, :1])
    mem = mem + w * (cur - mem)
    var = (1 - w) ** 2 * var + w * w
    return mem + M.R_MAX * torch.sqrt(var) * torch.tanh(o[:, 1:2]), mem, var, torch.tanh(o[:, 2:])


def export(core, path):
    core = core.cpu().eval()
    torch.onnx.export(core, (torch.zeros(1, 4 * M.PLANES, 120, 120),), str(path), input_names=["x"],
                      output_names=["y"], opset_version=12, dynamo=False)
