"""0.6 cekirdeginin kucuk agini egitir (RTX 4070). Benzetim de ekran kartinda: sahne + kafa hareketi (kayma, yana
yatma, yaklasma) + pozlama bulanikligi + yuruyen, duran, kalkan insanlar + lambalar + kamera gurultusu.

  .nvg-ai/venv_gpu/Scripts/python.exe -m ai.core_train --size 60 --steps 30000 --out .nvg-ai/runs/cekirdek_60
Kayip her kare icin ayri log(MSE): duran temiz sahne ile hareketli zor sahne esit onem gorur, temizlik feda edilmez.
Yalniz yapay sahnelerle egitilir; gercek kayitlar sinava kalir (ai/exam.py).
"""
import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ai import core_model as T
from ai.memory_train import HOME, load_bank, load_real_noise
from nvg import core as C
from nvg import net as N


class Sim:
    def __init__(self, bank, noise, n, t, seed):
        self.bank, self.noise, self.n, self.t, self.dev = bank, noise, n, t, bank.device
        self.g = torch.Generator(self.dev).manual_seed(seed)
        a = torch.arange(n, device=self.dev, dtype=torch.float32) - (n - 1) / 2
        self.Y, self.X = torch.meshgrid(a, a, indexing="ij")
        self.w = torch.complex(self.X, self.Y)
        fy, fx = torch.fft.fftfreq(320, device=self.dev)[:, None], torch.fft.rfftfreq(320, device=self.dev)[None]
        self.freq = torch.sqrt(fy ** 2 + fx ** 2).clamp(min=1 / 320)

    def u(self, lo, hi, *s):
        return lo + (hi - lo) * torch.rand(*s, generator=self.g, device=self.dev)

    def lu(self, lo, hi, *s):
        return torch.exp(self.u(math.log(lo), math.log(hi), *s))

    def z(self, *s):
        return torch.randn(*s, generator=self.g, device=self.dev)

    def p(self, q, *s):
        return torch.rand(*s, generator=self.g, device=self.dev) < q

    def look(self, scene, a, d):
        """scene (B,1,S,S); benzerlik donusumu a*w + d (karmasik, sahne merkezine gore)"""
        s = scene.shape[-1]
        q = (a[:, None, None] * self.w + d[:, None, None]) * 2 / s
        return F.grid_sample(scene, torch.stack([q.real, q.imag], -1), mode="bicubic", padding_mode="reflection", align_corners=False)

    def scenes(self, b):
        im = self.bank[torch.randint(len(self.bank), (b,), generator=self.g, device=self.dev)]
        for d in ((-1,), (-2,)):
            im = torch.where(self.p(.5, b, 1, 1, 1), im.flip(d), im)
        im = torch.where(self.p(.5, b, 1, 1, 1), im.transpose(-1, -2), im)
        f = torch.fft.rfft2(self.z(b, 1, 320, 320)) * self.freq ** -self.u(.9, 1.5, b, 1, 1, 1)      # dogal doku: 1/f
        q = torch.fft.irfft2(f, s=(320, 320))
        q = (q / q.std((2, 3), keepdim=True) * .22 + .45).clamp(0, 1)
        w = self.u(.25, 1, b, 1, 1, 1) * self.p(.35, b, 1, 1, 1)
        im = (1 - w) * im + w * q
        return im ** self.u(.8, 2.5, b, 1, 1, 1)

    def camera(self, b):
        """(a, d): her kare icin olcek/yatma ve konum; hiz (piksel/kare)"""
        t = self.t
        kind = self.u(0, 1, b)
        v = self.lu(.8, 10, b) * (kind > .4)
        ang = self.u(0, 2 * math.pi, b)
        tt = torch.arange(t, device=self.dev, dtype=torch.float32)[None]
        go = torch.sigmoid((tt - self.u(-t, t, b, 1)) * 1.5)                      # bazen dizi ortasinda kalkis
        go = torch.where(self.p(.25, b, 1), 1 - go, go)                           # bazen durus
        vel = torch.polar(v, ang)[:, None] * go * (1 + .25 * torch.sin(self.u(.1, .6, b, 1) * tt))
        sway = torch.complex(*(self.lu(.05, .8, b, 1) * torch.sin(self.u(.1, .9, b, 1) * tt + self.u(0, 6.3, b, 1)) for _ in range(2)))
        vel = vel + sway + .08 * torch.complex(self.z(b, t), self.z(b, t))
        d = torch.cumsum(vel, 1) + torch.complex(self.u(-30, 30, b, 1), self.u(-30, 30, b, 1))
        th = torch.cumsum(self.z(b, 1) * self.lu(.0005, .012, b, 1) * torch.cos(self.u(0, .3, b, 1) * tt) + .0003 * self.z(b, t), 1)
        zm = torch.cumsum(self.z(b, 1) * .0015 * self.p(.5, b, 1), 1) * (tt + 1)
        return torch.complex(1 + zm.clamp(-.08, .08), th), d, vel

    def light(self, b):
        """(b, t, n, 1) isik orani: yavas kayan parlaklik, satir satir okumada yavas yuruyen yatay bantlar, az da kareden
        kareye titreme. 22 Ara 2026, gercek kayitlarda olculdu: %1-6, art arda kareler ~0.95 iliskili, bantlar %2-3.
        Onceki surum bagimsiz %0.8 titreme veriyordu; ag gercek lamba isiginda kapiyi acip gurultu geciriyordu"""
        rho, e = self.u(.8, .99, b), self.z(b, self.t)
        slow = [e[:, 0]]
        for j in range(1, self.t):
            slow.append(rho * slow[-1] + (1 - rho ** 2).sqrt() * e[:, j])
        slow = torch.stack(slow, 1) * self.lu(.002, .06, b, 1) * self.p(.5, b, 1)
        fast = self.z(b, self.t) * self.lu(.001, .01, b, 1) * self.p(.3, b, 1)
        tt = torch.arange(self.t, device=self.dev, dtype=torch.float32)[None]
        ph = self.u(0, 1, b, 1) + self.lu(.005, .3, b, 1) * torch.where(self.p(.5, b, 1), 1., -1.) * tt
        band = torch.sin(2 * math.pi * (self.lu(.3, 3, b, 1, 1) / 240 * self.Y[:, 0] + ph[..., None])) * self.lu(.003, .04, b, 1, 1) * self.p(.35, b, 1, 1)
        return (1 + (slow + fast)[..., None] + band).clamp(.6, 1.5)[..., None]

    def batch(self, b):
        n, t = self.n, self.t
        kind = self.u(0, 1, b)
        amp = torch.where(kind < .12, self.u(0, .6, b), torch.where(kind > .92, self.lu(80, 1500, b), self.lu(.6, 80, b)))[:, None, None, None]
        base = (self.u(0, 3, b) * self.p(.5, b) + self.lu(5, 200, b) * self.p(.15, b))[:, None, None, None]
        scene = amp * self.scenes(b) + base
        yy, xx = torch.meshgrid(*[torch.arange(320, device=self.dev)] * 2, indexing="ij")
        for _ in range(2):                                                         # sokak lambasi, pencere
            c, r, on = self.u(60, 260, b, 2), self.u(1, 7, b), self.p(.15, b)
            lamp = ((yy - c[:, :1, None]) ** 2 + (xx - c[:, 1:, None]) ** 2 <= r[:, None, None] ** 2) & on[:, None, None]
            scene = torch.where(lamp[:, None], self.lu(100, 3800, b, 1, 1, 1), scene)
        scene = scene.clamp(max=3800)
        a, d, vel = self.camera(b)
        # pozlama: uzun / kisa (telafi 2x) / dizi ortasinda gecis; aydinlikta dusuk kazanc
        q, sw = self.u(0, 1, b, 1), torch.randint(2, t, (b, 1), generator=self.g, device=self.dev)
        tt = torch.arange(t, device=self.dev)[None]
        c = 1.0 + ((q < .25) | ((q > .85) & (tt >= sw)) | ((q > .7) & (q < .85) & (tt < sw))).float()
        gain = torch.where(self.p(.8, b), torch.full((b,), C.REF_GAIN, device=self.dev), self.u(3, 16, b))
        scale = c * (C.REF_GAIN / gain)[:, None]
        k = C.SHOT_G * gain[:, None] * scale
        r = torch.sqrt((C.READ_G * gain) ** 2 + C.READ_0 ** 2)[:, None] * scale
        # nesneler: buyuk bir disk (dokulu) ve 6 kucuk insan; sahneyle birlikte ama kendi hizlariyla
        other = (amp * self.scenes(b)).clamp(max=3800)
        J = 6
        o0 = torch.complex(self.u(-n / 2.2, n / 2.2, b, J), self.u(-n / 2.2, n / 2.2, b, J))
        ov = torch.polar(self.lu(.2, 3.5, b, J), self.u(0, 6.3, b, J))
        t0, mode = torch.randint(1, t, (b, J), generator=self.g, device=self.dev), self.u(0, 1, b, J)
        run = tt[:, None].expand(b, J, t)
        run = torch.where((mode < .2)[..., None], (run - t0[..., None]).clamp(min=0),          # durur, sonra kalkar
                          torch.where((mode < .4)[..., None], torch.minimum(run, t0[..., None]), run))   # yurur, sonra durur
        run = run * (mode < .85)[..., None]                                                    # bir kismi hep durur
        ref = torch.randint(0, t, (b, 1), generator=self.g, device=self.dev)
        rel = d - torch.gather(d, 1, ref)
        obj = o0[..., None] + ov[..., None] * (run - torch.gather(run, 2, ref[:, None].expand(b, J, 1))) - rel[:, None]
        hh, ww = self.u(5, 16, b, J), self.u(2.5, 7, b, J)
        con = self.lu(.8, 8, b, J) * torch.where(self.p(.65, b, J), 1., -1.) * self.p(.6, b, J)
        dc = torch.complex(self.u(-n / 2, n / 2, b), self.u(-n / 2, n / 2, b))
        dv, dr, has = torch.complex(self.z(b), self.z(b)) * 2.5, self.u(4, 26, b), self.p(.3, b)
        light = self.light(b)
        fpn, rowamp = self.z(b, n, n) * self.u(0, .08, b, 1, 1), self.u(0, .07, b, 1, 1)
        real, level = self.p(.5, b), self.u(.93, 1.1, b, 1, 1)                     # gurultu modeli birebir tutmayabilir
        N0, hN, wN = self.noise.shape
        i0 = torch.randint(N0 - t + 1, (b,), generator=self.g, device=self.dev).tolist()
        y0 = torch.randint(hN - n + 1, (b,), generator=self.g, device=self.dev).tolist()
        x0 = torch.randint(wN - n + 1, (b,), generator=self.g, device=self.dev).tolist()
        nz = torch.stack([self.noise[i:i + t, y:y + n, x:x + n] for i, y, x in zip(i0, y0, x0)])
        clean, noisy, mask = [], [], []
        for j in range(t):
            exp = .66 / c[:, j]
            s = sum(self.look(scene, a[:, j], d[:, j] + vel[:, j] * exp * e) for e in (-.4, -.2, 0., .2, .4)) / 5
            s = s[:, 0].clamp(min=0)
            at = dc + dv * j - (d[:, j] - d[:, 0])                                         # disk dokusuyla birlikte kayar
            disc = ((self.w - at[:, None, None]).abs() <= dr[:, None, None]) & has[:, None, None]
            s = torch.where(disc, self.look(other, torch.ones_like(a[:, j]), -at)[:, 0].clamp(min=0), s)
            cx, cy = obj[:, :, j].real[..., None, None], obj[:, :, j].imag[..., None, None]
            cov = (ww[..., None, None] / 2 + .5 - (self.X - cx).abs()).clamp(0, 1) * (hh[..., None, None] / 2 + .5 - (self.Y - cy).abs()).clamp(0, 1)
            sd = torch.sqrt(k[:, j, None, None] * s + r[:, j, None, None] ** 2)
            s = (s + sd * (con[..., None, None] * cov).sum(1)).clamp(0, 4000) * light[:, j]
            u = torch.where(real[:, None, None], nz[:, j], self.z(b, n, n) + rowamp * self.z(b, n, 1) + fpn)
            clean.append(s)
            noisy.append(s + level * (r[:, j, None, None] * u + torch.sqrt(k[:, j, None, None] * s) * self.z(b, n, n)))
            mask.append(((cov > .5) & (con[..., None, None] != 0)).any(1).float())
        m = torch.stack(mask, 1)
        ghost = F.max_pool3d(F.pad(m[:, None], (0, 0, 0, 0, 4, 0)), (5, 1, 1), 1)[:, 0]        # nesne ya da az once biraktigi yer
        return torch.stack(noisy, 1), torch.stack(clean, 1), ghost, k, r, a, d, vel.abs()


def relpose(a1, d1, a2, d2):
    """1 izgarasindan 2 kamerasina (dy, dx, yatma, olcek)"""
    a, d = a1 / a2, (d1 - d2) / a2
    return torch.stack([d.imag, d.real, a.imag, a.real - 1], 1)


def unroll(net, x, k, r, a, d, speed, sim, clean, train=True):
    """diziyi calistirir. Doner: cikti ve hedef (VST birimi, hafiza izgarasinda)"""
    b, t = x.shape[:2]
    par = lambda j: (k[:, j, None, None, None], r[:, j, None, None, None])                     # noqa: E731
    K, R = par(0)
    cur = T.vst(x[:, 0, None], K, R)
    mem, var, hold = cur, torch.ones_like(cur), torch.zeros_like(cur)
    hid = torch.zeros(b, N.HID, *cur.shape[-2:], device=cur.device)
    ga, gd = a[:, 0].clone(), d[:, 0].clone()
    v0 = sim.lu(C.MIN_WEIGHT / 2, 1.0, b, 1, 1, 1)                                              # uzun birikmis hafizayla basla
    warm = sim.p(.55, b, 1, 1, 1)                                                               # kalani yeni sahne: ani donusten sonra
    mem = torch.where(warm, T.vst(clean[:, 0, None], K, R) + v0.sqrt() * sim.z(*cur.shape), mem)
    var = torch.where(warm, v0, var)
    # izleyicinin hatasi (px): ayrintili sahnede 0.01-0.1, ayrintisizda buyur. 22 Ara 2026, olculen: 0.04 (yururken 0.11,
    # ceyrek isikta 0.2'ye kadar). Once her sahnede 0.4'e kadar hata veriliyordu; ag sabit goruntude bile kenarlarda
    # hafizaya guvenmeyip gurultu geciriyordu
    grad = (T.vst(clean[:, 0, None], K, R).diff(dim=3) ** 2).mean((1, 2, 3)).sqrt()
    miss = torch.sqrt(sim.lu(.01, .1, b) ** 2 + (.005 / grad.clamp(min=.01)) ** 2).clamp(max=.4)[:, None]
    outs, tgts = [], []
    for j in range(1, t):
        K0, R0, (K, R) = K, R, par(j)
        lin = ((.5 * K0 * mem.clamp(min=0)) ** 2 - R0 ** 2) / K0
        pos = lin.clamp(min=0)
        var = var * (K0 * pos + R0 ** 2) / (K * pos + R ** 2)
        mem = T.vst(lin, K, R)
        u = relpose(ga, gd, a[:, j], d[:, j])
        err = torch.cat([sim.z(b, 2) * miss, sim.z(b, 2) * miss * .006], 1)
        err[:, :2] += sim.z(b, 2) * (8 * miss).clamp(max=1.2) * sim.p(.01, b, 1)                # arada bir yanlis hizalama
        n = (u[:, :2] + err[:, :2]).round()
        gd = gd - ga * torch.complex(n[:, 1], n[:, 0])
        u = relpose(ga, gd, a[:, j], d[:, j]) + err
        both = T.place(T.vst(torch.stack([x[:, j], clean[:, j]], 1), K, R), u)
        cur = both[:, :1]
        one, zero = torch.ones_like(var), torch.zeros_like(var)
        state, ok = T.shift(torch.cat([mem, var, hold, hid], 1), n.long(), torch.cat([cur, one, zero, zero, zero], 1))
        mem, var, hold, hid = state.split([1, 1, 1, N.HID], 1)
        lost = sim.p(.01, b, 1, 1, 1)
        mem, var, hold = torch.where(lost, cur, mem), torch.where(lost, 1.0, var), torch.where(lost, 0.0, hold)
        hid = torch.where(lost, 0.0, hid)
        mem, both = T.match_light(mem, both, var, K, R)                                         # hedef de hafizanin isiginda
        cur, tgt = both.split(1, 1)
        o, mem, var, hold, hid = T.step(net, cur, mem, var, hold, hid, 2 * R / K, speed[:, j, None, None, None])
        fresh = ~ok | lost
        var, hold = torch.where(fresh, 1.0, var), torch.where(fresh, 0.0, hold)
        outs.append(o)
        tgts.append(tgt)
        turn = (u[:, 2:].abs().amax(1) > C.TURN_MAX)
        if turn.any():
            back = T.place(mem, relpose(a[:, j], d[:, j], ga, gd))
            mem = torch.where(turn[:, None, None, None], back, mem)
            ga, gd = torch.where(turn, a[:, j], ga), torch.where(turn, d[:, j], gd)
    return torch.stack(outs, 1), torch.stack(tgts, 1)


def errors(o, y, mask):
    """kare basina zemin ve hedef MSE; hedefi olmayan karede maske 0"""
    e, m = ((o - y) ** 2)[:, :, 0, 3:-3, 3:-3], mask[:, 1:, 3:-3, 3:-3]
    bg = (e * (1 - m)).sum((2, 3)) / (1 - m).sum((2, 3)).clamp(min=1)
    return bg, (e * m).sum((2, 3)) / m.sum((2, 3)).clamp(min=1), (m.sum((2, 3)) > 12).float()


def loss_fn(o, y, mask, lam):
    bg, tg, has = errors(o, y, mask)
    return .5 * torch.log(bg + 1e-3).mean() + lam * .5 * (torch.log(tg + 5e-3) * has).sum() / has.sum().clamp(min=1)


@torch.no_grad()
def validate(net, bank, noise, n, t, batches=6):
    """cekirdege gore kazanc (dB): zemin, hedef"""
    r = []
    for i in range(batches):
        sim = Sim(bank, noise, n, t, 900 + i)
        x, cl, m, k, q, a, d, v = sim.batch(8)
        st = sim.g.get_state()
        row = []
        for net_ in (net, None):
            sim.g.set_state(st)
            o, y = unroll(net_, x, k, q, a, d, v, sim, cl)
            bg, tg, has = errors(o, y, m)
            row += [torch.log10(bg + 1e-3).mean().item(), ((torch.log10(tg + 5e-3) * has).sum() / has.sum()).item()]
        r.append(row)
    r = torch.tensor(r).mean(0) * 10
    return (r[2] - r[0]).item(), (r[3] - r[1]).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="60", choices=T.SIZES)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lam", type=float, default=.3, help="hareketli hedef ve hayalet bolgesinin agirligi")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--init")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev, out = torch.device("cuda"), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    bank = load_bank(HOME / "data/bank_v2_1_300_train.npz", dev)
    val = load_bank(HOME / "data/bank_v2_2_60_val.npz", dev)
    rec = HOME / "ham/001/gece66.npz"
    k, r = C.noise()
    unit = lambda s: load_real_noise(rec, dev, s) / r                                          # noqa: E731
    noise, vnoise = unit(slice(0, 220)), unit(slice(220, 300))
    net = T.Net(*T.SIZES[a.size]).to(dev)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location=dev)["net"])
    sim = Sim(bank, noise, a.crop, a.frames, a.seed)
    avg = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(.999 if a.steps > 6000 else .995))
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 300) * (.02 + .98 * .5 * (1 + math.cos(math.pi * min(1, i / a.steps)))))
    print(f"{a.size}: {sum(p.numel() for p in net.parameters())} parametre", flush=True)
    t0, run = time.time(), 0.0
    for i in range(1, a.steps + 1):
        x, cl, m, k, r, pa, pd, v = sim.batch(a.batch)
        o, y = unroll(net, x, k, r, pa, pd, v, sim, cl)
        loss = loss_fn(o, y, m, a.lam)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if torch.isfinite(loss):
            opt.step()
            avg.update_parameters(net)
        sched.step()
        run = loss.item() if i == 1 else .98 * run + .02 * loss.item()
        if i in (1, 100) or i % 1000 == 0 or i == a.steps:
            g = validate(avg.module, val, vnoise, a.crop, a.frames)
            ck = {"net": avg.module.state_dict(), "size": a.size, "step": i, "args": vars(a)}
            torch.save(ck, out / "son.pt")
            if i % 5000 == 0:
                torch.save(ck, out / f"adim{i}.pt")
            print(f"{i}: kayip {run:.3f} | cekirdege gore zemin {g[0]:+.2f} dB, hedef {g[1]:+.2f} dB | {(time.time() - t0) / i:.3f} sn/adim", flush=True)


if __name__ == "__main__":
    main()
