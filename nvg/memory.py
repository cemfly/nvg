"""Hafizali gurultu temizleyici, calisma ani (numpy). Egitim ayni islemleri torch'ta yapar:
ai/memory_model.py; ikisinin esitligi tests/test_memory.py'de sinanir.

Veri dogrusal isik biriminde girer (DN, siyahin ustu), gurultuyu her isikta 1 yapan donusumle
(VST) islenir, dogrusal cikar. Her karede:
  hafiza  = hafiza + w * (kare - hafiza)          w: modelin piksel basina karari (0.03..1)
  goruntu = hafiza + r,  |r| <= R * hafizanin beklenen gurultusu
Hafizaya yalniz olcum girer, modelin duzeltmesi (r) girmez: uydurma birikemez, gurultuden buyuk
yapi silinemez. V, hafizanin gurultu varyansidir (tek kare = 1); w'den tam olarak hesaplanir.
"""
import threading

import numpy as np

from nvg.pipeline import box_blur, shift_fill

SHOT, READ = 0.079, 1.27       # varyans = SHOT * isaret + READ^2 (DN, 21.8x kazanc; 14 Ara 2026 olcumu)
W_MIN = 0.03
R_MAX = 1.5
PLANES, HIDDEN = 6, 2          # girdi duzlemleri: kare, hafiza, fark, gurultu, 2 gizli


def vst(s, c=1.0):
    """c: kisa pozlama telafisi (isaret c katla carpilmis); gurultu std'si ~1 olur"""
    k = SHOT * c
    return 2.0 / k * np.sqrt(np.maximum(k * s + (READ * c) ** 2, 0.0))


def unvst(v, c=1.0):
    k = SHOT * c
    return ((0.5 * k * np.maximum(v, 0.0)) ** 2 - (READ * c) ** 2) / k


def lerp_up8(a):
    """8 kat dogrusal buyutme (torch interpolate, align_corners=False ile ayni)"""
    for _ in range(2):
        k = a.shape[0]
        x = np.clip((np.arange(8 * k) + 0.5) / 8 - 0.5, 0, k - 1)
        i = np.minimum(x.astype(np.intp), k - 2)
        f = (x - i).astype(np.float32)[:, None]
        lo = a[i]
        a = (lo + f * (a[i + 1] - lo)).T
    return a


def local_mean(p):
    h, w = p.shape
    return lerp_up8(p.reshape(h // 8, 8, w).mean(axis=1).reshape(h // 8, w // 8, 8).mean(axis=2))


def unshuffle(x):
    """(C,H,W) -> (1,4C,H/2,W/2), torch pixel_unshuffle sirasi"""
    c, h, w = x.shape
    return np.ascontiguousarray(x.reshape(c, h // 2, 2, w // 2, 2).transpose(0, 2, 4, 1, 3)).reshape(1, 4 * c, h // 2, w // 2)


def shuffle(x):
    _, c, h, w = x.shape
    return x.reshape(c // 4, 2, 2, h, w).transpose(0, 3, 1, 4, 2).reshape(c // 4, 2 * h, 2 * w)


def make_planes(cur, mem, var, hid):
    m = local_mean(mem)
    z = box_blur(cur - mem, 3) / np.sqrt(var + 1.0)                 # duragan bolgede std ~1/3
    x = np.empty((PLANES,) + cur.shape, np.float32)
    x[0] = np.clip((cur - m) * 0.25, -8, 8)
    x[1] = np.clip((mem - m) * 0.25, -8, 8)
    x[2] = np.clip(z, -8, 8)
    x[3] = np.sqrt(var)
    x[4:] = hid
    return x


class MemoryDenoiser:
    """core: (1,24,H/2,W/2) -> (1,16,H/2,W/2) (onnxruntime, NCS2 ya da torch)"""

    def __init__(self, core):
        self.core = core
        self.reset()

    def reset(self):
        self.mem = None                # VST biriminde hafiza
        self.c = 1.0

    def step(self, s, shift=(0, 0), c=1.0):
        """s: DN (kisa pozlama telafisi uygulanmis), shift: bas hareketi kaymasi; None = hizalanamadi,
        hafiza silinir. Doner: temiz goruntu (DN)"""
        cur = vst(s, c).astype(np.float32)
        if self.mem is None or shift is None:
            self.mem, self.var = cur.copy(), np.ones_like(cur)
            self.hid = np.zeros((HIDDEN,) + cur.shape, np.float32)
        else:
            if c != self.c:            # gurultu birimi degisti: hafizayi yeni birime cevir
                lin = unvst(self.mem, self.c)
                noise = lambda k: SHOT * k * np.maximum(lin, 0) + (READ * k) ** 2      # noqa: E731
                self.var = (self.var * noise(self.c) / noise(c)).astype(np.float32)
                self.mem = vst(lin, c).astype(np.float32)
            if shift != (0, 0):
                self.mem = shift_fill(self.mem, *shift, cur)
                self.var = shift_fill(self.var, *shift, np.ones_like(cur))
                self.hid = np.stack([shift_fill(h, *shift, np.zeros_like(cur)) for h in self.hid])
        self.c = c
        o = shuffle(self.core(unshuffle(make_planes(cur, self.mem, self.var, self.hid))))
        w = W_MIN + (1 - W_MIN) / (1 + np.exp(-o[0]))
        self.mem = self.mem + w * (cur - self.mem)
        self.var = (1 - w) ** 2 * self.var + w * w
        self.hid = np.tanh(o[2:])
        return unvst(self.mem + R_MAX * np.sqrt(self.var) * np.tanh(o[1]), c)


_WIN = {}


class Tracker:
    """bas hareketi: temiz hafiza ile gurultulu kare arasinda kayma. nvg.pipeline.find_shift'ten
    farki: frekanslar hafizanin gucuyle agirliklanir (gurultunun baskin oldugu frekanslar oy
    kullanmaz) ve onceki kaymanin cevresinde daha dusuk esik yeter. 14 Ara 2026: 1/4 isikta
    15 derece/sn donuste bulunamayan kare %47 -> %0."""

    def __init__(self, max_shift=60, radius=12, near_z=7.5, far_z=8.0):
        self.max, self.rad, self.near_z, self.far_z = max_shift, radius, near_z, far_z
        self.last = (0, 0)

    def find(self, mem, cur):
        """(dy, dx); emin degilse: dururken (0, 0), donerken None (hafiza silinsin)"""
        from nvg.pipeline import _half, _subpixel
        a, b = box_blur(_half(mem), 3), box_blur(_half(cur), 3)
        h, w = a.shape
        if (h, w) not in _WIN:
            yy, xx = np.abs(np.fft.fftfreq(h, 1 / h))[:, None], np.abs(np.fft.fftfreq(w, 1 / w))[None]
            _WIN[(h, w)] = (np.outer(np.hanning(h), np.hanning(w)).astype(np.float32),
                            (yy <= self.max / 2) & (xx <= self.max / 2), np.fft.fftfreq(h, 1 / h)[:, None], np.fft.fftfreq(w, 1 / w)[None])
        win, ok, fy, fx = _WIN[(h, w)]
        fa, fb = np.fft.rfft2((a - a.mean()) * win), np.fft.rfft2((b - b.mean()) * win)
        r = np.fft.irfft2(fa.conj() * fb / (np.abs(fa) * np.median(np.abs(fb)) + 1e-9), s=(h, w))
        m, sd = r.mean(), r.std() + 1e-12
        near = ok & (np.abs(fy - self.last[0] / 2) <= self.rad / 2) & (np.abs(fx - self.last[1] / 2) <= self.rad / 2)
        for area, z in ((near, self.near_z), (ok, self.far_z)):
            py, px = np.unravel_index(int(np.argmax(np.where(area, r, -np.inf))), r.shape)
            if (r[py, px] - m) / sd >= z:
                self.last = (int(round(2 * (fy[py, 0] + _subpixel(r[:, px], py, h)))),
                             int(round(2 * (fx[0, px] + _subpixel(r[py], px, w)))))
                return self.last
        turning = max(abs(self.last[0]), abs(self.last[1])) > 3
        self.last = (self.last[0] // 2, self.last[1] // 2) if turning else (0, 0)
        return None if turning else (0, 0)


class Guarded:
    """cekirdekleri sirayla dener: ilk calisan kullanilir. Her cagri ayri is parcacigindadir; hata
    verir ya da timeout'u asarsa (USB takildi) o cekirdek birakilir, siradakine gecilir."""

    def __init__(self, cores, timeout=0.25, log=print):
        self.cores, self.timeout, self.log = list(cores), timeout, log
        self._pool = None
        self._quit = threading.Event()
        self._seeker = None

    @property
    def name(self):
        return self.cores[0][0] if self.cores else "yok"

    def __call__(self, x):
        from concurrent.futures import ThreadPoolExecutor
        while self.cores:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(1, thread_name_prefix="model")
            current = self.cores[0]
            try:
                return self._pool.submit(current[1], x).result(self.timeout)
            except Exception as e:
                self.cores.remove(current)
                self.log(f"{current[0]} birakildi ({type(e).__name__} {e}); siradaki: {self.name}")
                self._pool.shutdown(wait=False)
                self._pool = None
        raise RuntimeError("calisan model cekirdegi kalmadi")

    def adopt(self, name, make, every=10.0):
        """make() basarili olana kadar arkada dener; hazir cekirdek en one gecer"""
        def seek():
            last = None
            while not self._quit.is_set():
                try:
                    core = make()
                except Exception as e:
                    if str(e) != last:
                        last = str(e)
                        self.log(f"{name} henuz yok: {e}")
                    self._quit.wait(every)
                    continue
                if self._quit.is_set():
                    core.close()
                    return
                self.cores.insert(0, (name, core))
                self.log(f"{name} devrede")
                return
        self._seeker = threading.Thread(target=seek, daemon=True, name="ncs2-ara")
        self._seeker.start()

    def close(self):
        self._quit.set()
        if self._seeker is not None:
            self._seeker.join(3.0)
        for _, core in self.cores:
            if hasattr(core, "close"):
                core.close()
        self.cores = []


def _track(tracker, d, s, c):
    """MemoryDenoiser d'nin hafizasi ile yeni kare s arasindaki kayma"""
    if d.mem is None:
        return (0, 0)
    mem = d.mem if c == d.c else vst(unvst(d.mem, d.c), c)
    return tracker.find(mem, vst(s, c).astype(np.float32))


class Worker(threading.Thread):
    """Model arkada en guncel kareyle calisir (arada kalan kare atilir); show() beklemeden, hazir
    olan son temiz goruntuyu kafanin o anki konumuna kaydirip verir. Boylece modelin suresi ekran
    gecikmesine eklenmez. Goruse yeni giren kenar o anki (gurultulu) kareden gelir."""

    def __init__(self, denoiser, cfg, motion):
        super().__init__(daemon=True, name="hafiza")
        self.d, self.cfg, self.motion = denoiser, cfg, motion
        self.error, self.done, self.idle = None, 0, True
        self._job = self._ready = None
        self._wait_dt = 0.0
        self._quit = False
        self._cv = threading.Condition()
        self._front = Tracker()
        self.start()

    def show(self, s, dt, c):
        """s: dogrusal kare (DN). Doner: temiz goruntu (DN); hafiza henuz yoksa karenin kendisi"""
        if self.error is not None:
            raise self.error
        with self._cv:
            self._wait_dt += dt                          # atlanan karelerin suresi de sayilir
            self._job, self.idle = (s, c), False
            ready = self._ready
            self._cv.notify()
        if ready is None:
            return s
        ref, clean, k = ready                            # ref: temiz goruntu, VST biriminde
        if k != c:
            ref = vst(clean, c).astype(np.float32)
        d = self._front.find(ref, vst(s, c).astype(np.float32)) if self.cfg.align else (0, 0)
        if d is None:                                    # donuste kayboldu: eski sahneyi gosterme
            return box_blur(s, 3)
        return shift_fill(clean, *d, s)

    def run(self):
        back = Tracker()
        while True:
            with self._cv:
                while self._job is None and not self._quit:
                    self.idle = True
                    self._cv.wait(0.5)
                if self._quit:
                    return
                (s, c), self._job = self._job, None
                dt, self._wait_dt = self._wait_dt, 0.0
            try:
                shift = _track(back, self.d, s, c) if self.cfg.align else (0, 0)
                if self.cfg.motion:
                    self.motion.update(shift, dt)
                clean = self.d.step(s, shift, c).astype(np.float32)
                ready = vst(clean, c).astype(np.float32), clean, c
            except Exception as e:
                self.error = e
                return
            with self._cv:
                self._ready = ready
                self.done += 1

    def close(self, timeout=1.0):
        with self._cv:
            self._quit = True
            self._cv.notify()
        self.join(timeout)


def load(cfg, log=print):
    """ayarlara gore MemoryDenoiser: islemci hemen baslar, NCS2 hazir olunca devralir.
    Islemci yedegi yoksa NCS2 bir kez beklenir; o da olmazsa None."""
    cores = []
    x = np.zeros((1, 4 * PLANES, 120, 120), np.float32)
    if cfg.path(cfg.memory_spare).exists():
        try:
            from nvg.ai import onnx_session
            s = onnx_session(cfg.path(cfg.memory_spare), cfg.ai_threads)
            name = s.get_inputs()[0].name
            s.run(None, {name: x})
            cores.append(("islemci", lambda z: s.run(None, {name: z})[0]))
        except Exception as e:
            log(f"islemci yedegi yok: {e}")

    def stick():
        from nvg.ncs2 import Ncs2Core
        core = Ncs2Core(cfg.path(cfg.memory_model), cfg.path(cfg.ncs2_lib), x.shape, log)
        core(x)
        return core
    g = Guarded(cores, log=log)
    if cfg.ncs2 and cfg.path(cfg.memory_model).exists():
        if cores:
            g.adopt("NCS2", stick)
        else:
            try:
                g.cores.append(("NCS2", stick()))
            except Exception as e:
                log(f"NCS2 kullanilamiyor: {e}")
    if not g.cores:
        return None
    log(f"hafizali model: {g.name}")
    return MemoryDenoiser(g)
