"""0.6 cekirdeginin torch esi (nvg/core.py ile ayni islemler; esitlik tests/test_core.py'de) + kucuk ag."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from nvg import core as C
from nvg import net as N
from nvg.track import SHARP

SIZES = {"28": (16, 32), "60": (16, 32, 48), "35": (16, 32, 32)}


class Net(nn.Module):
    """yarim cozunurlukten baslayan kucuk U-Net; son katman sifirla baslar: egitim basinda sonuc cekirdegin kendisi"""

    def __init__(self, *ch):
        super().__init__()
        conv = lambda c: nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.ReLU())        # noqa: E731
        self.inp = nn.Conv2d(4 * N.IN, ch[0], 1)
        self.enc = nn.ModuleList(conv(c) for c in ch[:-1])
        self.down = nn.ModuleList(nn.Sequential(nn.Conv2d(a, b, 2, stride=2), nn.ReLU()) for a, b in zip(ch, ch[1:]))
        self.mid = nn.Sequential(conv(ch[-1]), *([conv(ch[-1])] if len(ch) == 2 else []))
        self.up = nn.ModuleList(nn.ConvTranspose2d(b, a, 2, stride=2) for a, b in zip(ch, ch[1:]))
        self.dec = nn.ModuleList(conv(c) for c in ch[:-1])
        self.out = nn.Conv2d(ch[0], 4 * N.OUT, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        x, skip = self.inp(x), []
        for e, d in zip(self.enc, self.down):
            x = e(x)
            skip.append(x)
            x = d(x)
        x = self.mid(x)
        for i in reversed(range(len(skip))):
            x = self.dec[i](skip[i] + self.up[i](x))
        return self.out(x)


def box(x, n):
    return F.avg_pool2d(F.pad(x, (n // 2,) * 4, mode="replicate"), n, 1)


def vst(s, k, r):
    return 2.0 / k * torch.sqrt(torch.clamp(k * s + r * r, min=0.0))


def cubic(f):
    return torch.stack([-.5 * f + f * f - .5 * f**3, 1 - 2.5 * f * f + 1.5 * f**3, .5 * f + 2 * f * f - 1.5 * f**3, -.5 * f * f + .5 * f**3])


def resample(a, u):
    """nvg.track.resample'in toplu esi. a (B,C,H,W), u (B,4): dy, dx, yatma, olcek"""
    b, ch, h, w = a.shape
    y, x = torch.arange(h, device=a.device, dtype=a.dtype), torch.arange(w, device=a.device, dtype=a.dtype)
    Y, X = (y - (h - 1) / 2)[None, :, None], (x - (w - 1) / 2)[None, None]
    dy, dx, th, zm = (u[:, i, None, None] for i in range(4))
    ty = Y + (h - 1) / 2 + dy + th * X + zm * Y
    iy = ty.floor()
    wy, iy = cubic(ty - iy), iy.long()
    g = lambda t, i, d: torch.gather(t, d, i[:, None].expand(b, ch, h, w))               # noqa: E731
    t = sum(wy[k][:, None] * g(a, (iy - 1 + k).clamp(0, h - 1), 2) for k in range(4))
    tx = X + (w - 1) / 2 + dx - th * Y + zm * X
    ix = tx.floor()
    wx, ix = cubic(tx - ix), ix.long()
    return sum(wx[k][:, None] * g(t, (ix - 1 + k).clamp(0, w - 1), 3) for k in range(4))


def _sharp6(f):
    g = lambda k, t: ((((((SHARP[k][6] * t + SHARP[k][5]) * t + SHARP[k][4]) * t + SHARP[k][3]) * t + SHARP[k][2]) * t      # noqa: E731
                       + SHARP[k][1]) * t + SHARP[k][0])
    return [g(k, f) for k in (0, 1, 2)] + [g(k, 1 - f) for k in (2, 1, 0)]


def place(a, u):
    """nvg.track.place'in toplu esi; a (B,C,H,W) VST biriminde, u (B,4)"""
    b, ch, h, w = a.shape
    y, x = torch.arange(h, device=a.device, dtype=a.dtype), torch.arange(w, device=a.device, dtype=a.dtype)
    Y, X = (y - (h - 1) / 2)[None, :, None], (x - (w - 1) / 2)[None, None]
    dy, dx, th, zm = (u[:, i, None, None] for i in range(4))

    six = torch.arange(-2, 4, device=a.device).view(1, 6, 1, 1)

    def line(t, pos, d, n):
        i = pos.floor()
        idx = (i.long()[:, None] + six).clamp(0, n - 1)                       # (B,6,H,W): tek gather
        idx = (idx.reshape(b, 1, 6 * h, w) if d == 2 else idx.permute(0, 2, 1, 3).reshape(b, 1, h, 6 * w)).expand(b, ch, -1, -1)
        p = torch.gather(t, d, idx)
        p = p.view(b, ch, 6, h, w) if d == 2 else p.view(b, ch, h, 6, w).transpose(2, 3)
        v = (torch.stack(_sharp6(pos - i), 1)[:, None] * p).sum(2)
        lo, hi = torch.minimum(p[:, :, 2], p[:, :, 3]), torch.maximum(p[:, :, 2], p[:, :, 3])
        s = (2 + .12 * (hi - lo)).clamp(max=6)
        return torch.minimum(torch.maximum(v, lo - s), hi + s)
    t = line(a, (Y + (h - 1) / 2 + dy + th * X + zm * Y).expand(b, h, w), 2, h)
    return line(t, (X + (w - 1) / 2 + dx - th * Y + zm * X).expand(b, h, w), 3, w)


def shift(x, n, fill):
    """nvg.pipeline.shift_fill'in toplu esi; n (B,2) tam sayi"""
    b, c, h, w = x.shape
    iy = torch.arange(h, device=x.device)[None] - n[:, :1]
    ix = torch.arange(w, device=x.device)[None] - n[:, 1:]
    ok = ((iy >= 0) & (iy < h))[:, None, :, None] & ((ix >= 0) & (ix < w))[:, None, None, :]
    B = torch.arange(b, device=x.device)[:, None, None]
    y = x.permute(0, 2, 3, 1)[B, iy.clamp(0, h - 1)[:, :, None], ix.clamp(0, w - 1)[:, None, :]].permute(0, 3, 1, 2)
    return torch.where(ok, y, fill), ok


def match_light(mem, cur, var, k, r):
    """nvg.core.match_light'in toplu esi; kare 16'nin kati. Kanallar: cur (gurultulu kare, istenirse temiz hedefi) ayni
    carpani alir. Oran sabit sayilir (egim yalniz hafizadan gecer)"""
    b, _, s, _ = mem.shape
    n = s // 16
    un = lambda v: ((.5 * k * v.clamp(min=0)) ** 2 - r * r) / k                          # noqa: E731
    lin = un(mem)
    with torch.no_grad():
        q = lambda v: v[:, 0, ::2, ::2].reshape(b, n, 8, n, 8).transpose(2, 3).reshape(b, n, n, 64)     # noqa: E731
        m, d = q(lin).mean(3), q(un(cur[:, :1]) - lin).sort(3).values[..., 31:33].mean(3)
        sd = 1.25 / 8 * torch.sqrt((k[:, 0] * m.clamp(min=0) + r[:, 0] ** 2) * (1 + q(var).mean(3)))
        A, D, g, h = m.clamp(min=0) / sd, d / sd, m.new_zeros(b, 1, 1), m.new_zeros(b, n, 1)
        for _ in range(4):
            w = A / (1 + ((D - A * g) / 3) ** 2) ** 2
            info = (w * A).sum((1, 2), keepdim=True)
            g = (w * D).sum((1, 2), keepdim=True) / (info + 1)
        g = g * (1 - 4 / (g * g * info).clamp(min=1e-6)).clamp(min=0)
        D = D - A * g
        for _ in range(3):
            w = A / (1 + ((D - A * h) / 3) ** 2) ** 2
            info = (w * A).sum(2, keepdim=True)
            h = (w * D).sum(2, keepdim=True) / (info + 1)
        h = h * (1 - (n - 2) / (h * h * info).sum(1, keepdim=True).clamp(min=1e-6)).clamp(min=0)
        z = D - A * h
        z = torch.where((z.abs() > C.LIGHT_Z) & (m > C.LIGHT_MIN), z * sd / m.clamp(min=C.LIGHT_MIN), 0.0)
        z = F.unfold(F.pad(z[:, None], (1, 1, 1, 1), mode="replicate"), 3).median(1).values.view(b, n, n).clamp(-C.LIGHT_MAX, C.LIGHT_MAX)
        w = (g + h).clamp(-C.LIGHT_WIDE, C.LIGHT_WIDE)
        g = 1 + C.LIGHT_RATE * w + z
        g = F.interpolate(torch.stack([g, g / (1 + w + z)], 1), scale_factor=16.0, mode="bilinear", align_corners=False)
        new = un(cur)
        new = vst(torch.where(new > 0, new * g[:, 1:], new), k, r)
    return vst(torch.where(lin > 0, lin * g[:, :1], lin), k, r), new


def slope(m):
    p = F.pad(box(m, 3), (1, 1, 1, 1), mode="replicate")
    g = torch.maximum((p[..., 1:-1, 2:] - p[..., 1:-1, :-2]).abs(), (p[..., 2:, 1:-1] - p[..., :-2, 1:-1]).abs()) * .5
    q = F.pad(g, (1, 1, 1, 1), mode="replicate")
    return torch.stack([g, q[..., :-2, 1:-1], q[..., 2:, 1:-1], q[..., 1:-1, :-2], q[..., 1:-1, 2:]]).amax(0)


def gate(cur, mem, var, black, speed):
    """black, speed: (B,1,1,1)"""
    z = (cur - mem) / torch.sqrt(1 + var + (C.LEVEL * (mem - black)) ** 2 + (C.SLOPE * slope(mem)) ** 2)
    near, single = box(z, 3).abs() * 3, z.abs()
    thr = 3.9 + 1.9 * (speed / 2).clamp(max=1)
    block = F.interpolate(box(F.avg_pool2d(z, 2), 3).abs() * 6 - thr, scale_factor=2.0, mode="nearest")
    g = (torch.maximum(torch.maximum(near - 4.4, single - 5.7), torch.minimum(block, near)) * .85).clamp(0, 1)
    return g * (box(g, 3) * 2.25 + (single - 4).clamp(min=0)).clamp(max=1)


def fuse(cur, mem, var, hold, g0, dg, ds):
    g = (g0 + dg).clamp(0, 1)
    hold = (hold + torch.where((box(g, 3) > C.PERSIST_G) | (g > .5), 1.0, -1.0)).clamp(0, C.PERSIST + 1)
    adopt = ((hold - (C.PERSIST - 1)).clamp(0, 1) + ds).clamp(0, 1)
    base = (var / (1 + var)).clamp(min=C.MIN_WEIGHT)
    w = torch.maximum(base, g)
    save = torch.maximum(torch.where(adopt > 0, base, base * (1 - g)), adopt * g.clamp(min=C.ADOPT))
    d = cur - mem
    return mem + w * d, (1 - w) ** 2 * var + w * w, mem + save * d, (1 - save) ** 2 * var + save * save, hold


_T = {}


def lut_correction(x, sigma):
    if x.device not in _T:
        from nvg.config import ROOT
        _T[x.device] = torch.from_numpy(C.load_table(ROOT / "models/nvg_tablo.npz").copy()).to(x.device)
    a = box(x, 3)
    b = box(a, 5)
    hi, mid, br = (x - a) / sigma, (a - b) / sigma, (b - box(b, 7)) / sigma
    with torch.no_grad():
        i = (hi.abs() * 3).clamp(max=15).long() * 12 + (mid.abs() * 9).clamp(max=11).long()
        i = i * 8 + (br.abs() * 12).clamp(max=7).long()
        i = i * 4 + (box(mid.abs(), 3) * 6 - 1).clamp(0, 3).long()
        A, B, D = (t[i] for t in _T[x.device])
    return ((A * hi + B * mid + D * br) * (1 - .26 * (mid.abs() + br.abs() - .7).clamp(0, 1))).clamp(-C.R_MAX, C.R_MAX)


def planes(cur, mem, var, g0, hold, hid):
    m = F.interpolate(F.avg_pool2d(mem, 8), scale_factor=8.0, mode="bilinear", align_corners=False)
    return torch.cat([((cur - m) * .25).clamp(-8, 8), ((mem - m) * .25).clamp(-8, 8),
                      (box(cur - mem, 3) / torch.sqrt(var + 1)).clamp(-8, 8), var.sqrt(), g0, hold / C.PERSIST, hid], 1)


def crisp(x):
    return torch.sign(x) * (x.abs() - N.DEAD).clamp(min=0) / (1 - N.DEAD) + N.LEAK * x


def step(net, cur, mem, var, hold, hid, black, speed):
    """hizalanmis durum -> goruntu (VST birimi), hafiza, varyans, israr, gizli"""
    g0 = gate(cur, mem, var, black, speed)
    dg = ds = dr = 0.0
    if net is not None:
        o = torch.tanh(F.pixel_shuffle(net(F.pixel_unshuffle(planes(cur, mem, var, g0, hold, hid), 2)), 2))
        dg, ds, dr, hid = crisp(o[:, :1]), crisp(o[:, 1:2]), o[:, 2:3], o[:, 3:]
    out, nv, mem, var, hold = fuse(cur, mem, var, hold, g0, dg, ds)
    sg = torch.sqrt(nv)
    return out + sg * (dr - lut_correction(out, sg)).clamp(-C.R_MAX, C.R_MAX), mem, var, hold, hid


def export(net, path):
    net = nn.Sequential(net.cpu().eval(), nn.Tanh())
    torch.onnx.export(net, (torch.zeros(1, 4 * N.IN, 120, 120),), str(path), input_names=["x"], output_names=["y"], opset_version=12, dynamo=False)


def load(path, dev="cpu"):
    k = torch.load(path, map_location=dev)
    n = Net(*SIZES[k["size"]]).to(dev)
    n.load_state_dict(k["net"])
    return n.eval(), k
