"""NvgDenoiser: gece gorus icin kucuk, zamansal bilgiyi kullanan gurultu temizleyici.

Girdi (N,4,H,W): o anki kare, hizli EMA, yavas EMA, gurultu haritasi (normalize, nvg.pipeline.make_input).
Cikti (N,1,H,W): temiz tahmin = taban + sinir * tanh(r / sinir)
  taban = yavas + w * (hizli - yavas); w (0-1, piksel basina): ogrenilmis hareket karari;
  duragan bolgede yavas EMA (temiz), hareketli bolgede hizli EMA (iz yok).
  r: uzamsal duzeltme, tabanin beklenen gurultusunun R_CLIP katiyla sinirli (nvg/pipeline.py):
  model gurultuden belirgin buyuk bir yapiyi silemez ya da uyduramaz.
Cekirdek yarim cozunurlukte calisir ve 8 kanal verir (4: r, 4: w logit); ONNX'e sadece cekirdek
aktarilir, PixelUnshuffle/PixelShuffle ve birlestirme nvg/ai.py'de numpy ile yapilir.
"""
import json

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from nvg import pipeline as pl


class Block(nn.Module):
    def __init__(self, c, dilation):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation, groups=c)
        self.pw = nn.Conv2d(c, c, 1)

    def forward(self, x):
        return x + self.pw(F.relu(self.dw(x)))


IN_CH = 4                                  # cur, hizli EMA, yavas EMA, gurultu


class Core(nn.Module):
    """(N,4*IN_CH,h,w) -> (N,8,h,w): 4 kanal duzeltme r, 4 kanal karisim logiti"""

    def __init__(self, width=24, dilations=(1, 2, 1, 2)):
        super().__init__()
        self.width, self.dilations = width, tuple(dilations)
        self.inp = nn.Conv2d(4 * IN_CH, width, 1)
        self.blocks = nn.ModuleList(Block(width, d) for d in self.dilations)
        self.out = nn.Conv2d(width, 8, 1)
        nn.init.zeros_(self.out.weight)        # baslangicta r = 0, w = 0.5: iki EMA'nin ortasi
        nn.init.zeros_(self.out.bias)

    def forward(self, z):
        x = F.relu(self.inp(z))
        for b in self.blocks:
            x = b(x)
        return self.out(x)


class NvgDenoiser(nn.Module):
    def __init__(self, width=24, dilations=(1, 2, 1, 2)):
        super().__init__()
        self.core = Core(width, dilations)
        self.unshuffle = nn.PixelUnshuffle(2)
        self.shuffle = nn.PixelShuffle(2)

    def forward(self, x):
        o = self.core(self.unshuffle(x))
        r, w = self.shuffle(o[:, :4]), torch.sigmoid(self.shuffle(o[:, 4:]))
        fast, slow, sig = x[:, 1:2], x[:, 2:3], x[:, 3:4]
        base = slow + w * (fast - slow)
        bound = pl.R_CLIP * sig * (pl.SIG_SLOW + (pl.SIG_FAST - pl.SIG_SLOW) * w) + 1e-4
        return base + bound * torch.tanh(r / bound)    # sinirli duzeltme (nvg/ai.py ile ayni)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def mflops(width, dilations, h=240, w=240):
    """240x240 kare basina carpma-toplama x2 (MFLOP)"""
    px = (h // 2) * (w // 2)
    per = 4 * IN_CH * width + len(dilations) * (width * 9 + width * width) + width * 8
    return 2 * px * per / 1e6


def export(model, onnx_path, npz_path, h=240, w=240):
    """cekirdegi ONNX'e, tum agirliklari npz'ye (numpy yedegi icin) yazar"""
    core = model.core.eval().cpu()
    z = torch.zeros(1, 4 * IN_CH, h // 2, w // 2)
    try:
        torch.onnx.export(core, (z,), str(onnx_path), input_names=["z"], output_names=["r"],
                          opset_version=17, dynamo=False)
    except Exception:
        prog = torch.onnx.export(core, (z,), dynamo=True)
        prog.save(str(onnx_path))
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in core.state_dict().items()}
    meta = json.dumps({"width": core.width, "dilations": list(core.dilations), "in_ch": IN_CH})
    np.savez(npz_path, meta=np.array(meta), **sd)
