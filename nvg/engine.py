"""0.6 hatti: ham kare (DN) -> ekran indeksi, ayni karede.

satir duzeltme -> izleyici -> cekirdek (hafiza, kapi, temizlik) -> kucuk ag (istege bagli) -> ton
Yedekler sirayla: ag hata verir ya da yavaslarsa bir sure birakilir (cekirdek tek basina surer); C derlenemezse
ayni hat numpy ile yavas calisir; hat hata verirse cagiran (nvg/app.py) klasik modlara doner.
"""
import time

import numpy as np

from nvg import core as C
from nvg import tone
from nvg.pipeline import Motion, build_luts, row_fix

DIM, LIT = 1.2, 1.8                # DN: sahne bundan karanliksa donerken de pozlama kisaltilmaz (22 Ara 2026: 66 ms,
                                   # karanlikta her hizda 33 ms'den 1.4-3.8 kat iyi; aydinlikta 12 derece/sn ustunde 33 ms iyi)
STILL_FOR, STILL_MAX = 2.0, 20.0   # uzun pozlama: kafa bu kadar sn, bu hizin (px/sn) altinda kalinca. 22 Ara 2026, 133 ms:
                                   # bugunku karanlikta 1.2, ceyrek isikta 1.6, 1/16'da 3 kat; yavas donuste (28 px/sn) 0.93
REST = 30.0                        # yavaslayan ag bu kadar saniye dinlendirilir, sonra yeniden denenir
WATCH = 20                         # yavaslik karari icin en az kare
SPARE, MARGIN = 4.0, 3.0           # kare suresinden ham toplamaya kalan pay; agi geri almak icin fazladan bosluk (ms)


class Engine:
    def __init__(self, cfg, log=print, net=None, clock=time.monotonic):
        """net: (1,32,120,120) -> (1,20,120,120) ya da None"""
        self.cfg, self.log, self.net, self.clock = cfg, log, net, clock
        table = C.load_table(cfg.path(cfg.core_table))
        try:
            from nvg import fast
            self.core, self.tone, self.row_fix = fast.FastCore(table), fast.FastTone(cfg.core_detail, cfg.core_floor), fast.row_fix
            self.kind = f"C, {fast.load().nvg_threads(cfg.core_threads)} cekirdek"
        except Exception as e:
            log(f"C cekirdegi yok, numpy ile yavas calisacak: {e}")
            self.core, self.tone, self.row_fix, self.kind = C.Core(table), tone.Tone(cfg.core_detail, cfg.core_floor), row_fix, "numpy"
        from nvg.raw import load_dark
        self.dark = load_dark(cfg.path(cfg.dark_map), cfg.hflip, cfg.vflip, log)
        if self.dark is not None and (cfg.dx or cfg.dy):
            from nvg.calib import shift_map
            self.dark = np.ascontiguousarray(shift_map(self.dark, cfg.dx, cfg.dy))
        self.dither = tone.dither() if cfg.dither else np.zeros((240, 240), np.float32)
        self.lut565, self.lut_rgb = build_luts(1.0, 0.0, 1.0, cfg.color)
        self.motion = Motion(cfg)
        self.lit, self.still = False, 0.0                          # still: kafanin durdugu sure (sn)
        self.core_ms = self.net_ms = 0.0
        self._net_frames, self._rest_until, self._cost = 0, None, 0.0
        self._use(net is not None)

    # ---- ag: calisiyor / dinleniyor / yok
    @property
    def mode(self):
        return "net" if self.core.net is not None else "core"

    def _use(self, on):
        if not on:
            self.core.net = None
        elif self.kind != "numpy":
            self.core.net = self._timed
        else:
            from nvg.net import Net
            self.core.net = Net(self._timed)
        self.core.hid = None if self.core.mem is None else np.zeros((C.HID, 240, 240), np.float32)
        self._net_frames = 0

    def _timed(self, x):
        t = self.clock()
        y = self.net(x)
        ms = (self.clock() - t) * 1000.0
        self.net_ms = ms if self._net_frames == 0 else self.net_ms + 0.1 * (ms - self.net_ms)
        self._net_frames += 1
        return y

    def _guard(self, frame_us=None):
        """her karede: ag kare kacirtiyorsa dinlendir. Dinlenme bitince ya da kare suresi uzayip (karanlik) ag yine
        sigar olunca geri al. frame_us: sensorun bu karedeki suresi; bilinmiyorsa core_ms gecerli"""
        if self.net is None:
            return
        budget = min(self.cfg.core_ms, frame_us / 1000 - SPARE) if frame_us else self.cfg.core_ms
        if self.core.net is not None:
            slow = self.net_ms > self.cfg.core_net_ms                   # isindi ya da baska is var: gercekten dinlensin
            if self._net_frames >= WATCH and (slow or self.core_ms > budget):
                self.log(f"ag yavas ({self.net_ms:.0f} ms, kare {self.core_ms:.0f} ms, butce {budget:.0f}): en cok {REST:.0f} sn agsiz")
                self._rest_until, self._cost = self.clock() + REST, float("inf") if slow else self.core_ms + MARGIN
                self._use(False)
        elif self._rest_until is not None and (self.clock() >= self._rest_until or frame_us and self._cost <= budget):
            self._rest_until = None
            self._use(True)

    @property
    def short(self):
        """kafa donerken kisa pozlama isteniyor mu"""
        return self.lit and self.motion.short

    @property
    def long(self):
        """karanlikta kafa duruyorken uzun pozlama isteniyor mu"""
        return self.cfg.core_long_ms * self.cfg.min_fps > 1000 and not self.lit and self.still >= STILL_FOR

    # ---- kare
    def process(self, dn, us, gain, dt=1 / 15, frame_us=None):
        """dn: siyahin ustundeki DN (float32); us, gain: karenin pozlamasi ve analog kazanci; frame_us: kare suresi"""
        t = self.clock()
        us, gain = us or C.REF_US, gain or C.REF_GAIN
        scale = C.exposure_scale(us, gain)
        s = dn if self.dark is None else dn - (gain / C.REF_GAIN) * self.dark
        if self.cfg.row_fix:
            s = self.row_fix(np.float32(s))
        s, par = np.float32(s * scale), C.noise(gain, scale)
        share = min(1.0, us / 1e6 / max(dt, 1e-3))                # pozlamanin kare suresindeki payi: bulaniklik icin
        self._guard(frame_us)
        try:
            clean = self.core.step(s, *par, share)
        except Exception as e:
            if self.core.net is None:
                raise
            self.log(f"ag hatasi, agsiz devam: {e}")            # kare yarim islenmis olabilir: hafiza bastan
            self.net = None
            self._use(False)
            self.core.reset()
            clean = self.core.step(s, *par, share)
        if self.cfg.motion:
            tr = self.core.tracker
            self.motion.update(None if tr.lost else tr.vel, dt)
            self.still = self.still + dt if self.motion.speed < STILL_MAX and not tr.lost else 0.0
        self.tone.snap = self.core.jumped
        idx = self.tone.index(clean, *par, self.core.sigma, self.dither)
        self.lit = self.tone.light > (DIM if self.lit else LIT)
        ms = (self.clock() - t) * 1000.0
        self.core_ms = ms if not self.core_ms else self.core_ms + 0.1 * (ms - self.core_ms)
        return idx

    def status(self):
        tr = self.core.tracker
        s = f"mod {'AG' if self.mode == 'net' else 'CEKIRDEK'} ({self.kind}) {self.core_ms:.0f} ms"
        if self.mode == "net":
            s += f", ag {self.net_ms:.0f} ms"
        s += f" | uyum {tr.score:.2f}" + (f" kayip {tr.lost}" if tr.lost else "") + f" | hiz {self.core.speed:.1f} px/kare"
        return s + f" | isik {self.tone.light:.1f} DN" + (" | hareket" if self.motion.moving else "")

    def close(self):
        pass


def load(cfg, log=print):
    """ayarlara gore Engine; tablo yoksa ya da bozuksa None (klasik modlar)"""
    net = None
    path = cfg.path(cfg.core_net)
    if cfg.core_net and path.exists():
        try:
            from nvg.ai import onnx_session
            sess = onnx_session(path, cfg.ai_threads)
            name = sess.get_inputs()[0].name
            out = sess.run(None, {name: np.zeros((1, 32, 120, 120), np.float32)})[0]
            if out.shape != (1, 20, 120, 120) or not np.isfinite(out).all():
                raise ValueError(f"beklenmeyen cikti {out.shape}")
            net = lambda x: sess.run(None, {name: x})[0]          # noqa: E731
        except Exception as e:
            log(f"ag yuklenemedi, agsiz cekirdek: {e}")
    try:
        e = Engine(cfg, log, net)
    except Exception as err:
        log(f"0.6 cekirdegi kullanilamiyor, klasik modlar: {err}")
        return None
    log(f"0.6 cekirdegi ({e.kind}), ag {'var' if net else 'yok'}")
    return e
