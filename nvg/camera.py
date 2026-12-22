"""Raspberry Pi HQ kamera (IMX477): AE tablosu genisletme, kare kirpma, zaman asimli kare okuma."""
import os
import time

os.environ.setdefault("LIBCAMERA_LOG_LEVELS", "*:ERROR")

from nvg import raw as rawmod

W = H = 240


def frame_limits(cfg):
    """kare suresi araligi (us): aydinlikta fps, karanlikta min_fps"""
    return (1_000_000 // cfg.fps, 1_000_000 // cfg.min_fps)


def exposure_table(cfg):
    """AE basamaklari: 1/fps pozlama ve 16x analog kazanca kadar hazir tabloyla ayni; o tavana gelince once pozlama
    1/min_fps'e uzar (kare hizi duser), sonra analog kazanc sensor sinirina. Pozlama basamaklari hep artar."""
    fast, slow = frame_limits(cfg)
    shutter, gain = [100, 10000, min(30000, fast * 3 // 4), fast], [1.0, 2.0, 4.0, 16.0]
    if slow > fast:
        return {"shutter": shutter + [slow], "gain": gain + [cfg.max_analog]}
    return {"shutter": shutter, "gain": gain[:3] + [cfg.max_analog]}


def make_tuning(cfg):
    from picamera2 import Picamera2
    t = Picamera2.load_tuning_file("imx477.json")
    agc = Picamera2.find_tuning_algo(t, "rpi.agc")
    for ch in agc.get("channels", [agc]):
        ch["exposure_modes"]["normal"] = exposure_table(cfg)
    return t


def square_crop(cam, log=print, timeout=2.0):
    """aktif alanin ortasindan kare kirpma (6 mm lensle ~43 derece)"""
    try:
        # sayisal wait = zaman asimi; kare gelmeyen kamerada sonsuza kadar beklemesin
        x, y, w, h = cam.capture_metadata(wait=timeout)["ScalerCrop"]
    except Exception as e:
        log(f"kirpma okunamadi, varsayilan kullaniliyor: {e}")
        return None
    side = min(w, h)
    return (x + (w - side) // 2, y + (h - side) // 2, side, side)


class FrameSource:
    """kameradan 240x240 parlaklik karesi; kare gelmezse TimeoutError. raw_on iken sensorun ham
    verisinden (float32), degilse ISP'nin Y duzleminden (uint8).
    factory: testler icin sahte kamera ureten fonksiyon."""

    def __init__(self, cfg, log=print, factory=None):
        self.cfg, self.log, self._factory = cfg, log, factory
        self.cam = None
        self.raw_on = cfg.raw
        self.linear = cfg.core         # 0.6 cekirdegi: ham DN ver, pozlamayi cekirdek hesaba katar
        self.motion = self.slow = False                        # slow: uzun pozlama (set_long)
        self.scale = 1.0               # son karede uygulanan pozlama telafisi
        self._exp, self._gain = 0, 1.0 # son karenin pozlamasi (us) ve analog kazanci
        self._long = None              # duragandaki son pozlama x kazanc
        self._settle = 0               # hareket bitti, uzun pozlama henuz gelmedi: kalan kare hakki
        self.shift, self._check = 0, True                      # ham degerin bit hizasi; ilk karede duzey denetlenir
        self.t_got = self.t_ready = 0.0                        # son karenin alindigi ve 240x240'a indigi an (monotonic)
        if self.raw_on:
            rawmod.load_native(log)

    @property
    def is_open(self):
        return self.cam is not None

    def open(self):
        self._check = True
        if self._factory is not None:
            self.cam = self._factory()
            try:
                self._layout(self.cam)
            except ValueError as e:
                self._raw_off(e)
            return
        try:
            self._open()
        except Exception as e:
            if not self.raw_on:
                raise
            self.raw_on = False
            try:
                self._open()
            except Exception:
                self.raw_on = True       # sorun ham akista degil, kamerada: geri gelince ham denensin
                raise
            self._raw_off(e)

    def _raw_off(self, reason):
        self.raw_on = False
        self.log(f"ham veri kullanilamiyor, ISP karesine donuldu: {reason}")

    def _layout(self, cam):
        """acilan ham akisin gercek bicimi: Pi 5 ayni istege 'SBGGR16' ile, 4 bit sola yasli deger verir"""
        ask = getattr(cam, "camera_configuration", None)
        if not self.raw_on or ask is None:
            return
        r = ask()["raw"]
        self.shift = rawmod.shift_of(r["format"])
        if tuple(r["size"]) != rawmod.SIZE:
            raise ValueError(f"beklenmeyen ham boy: {r['size']}")
        self.log(f"ham akis: {r['format']} {r['size'][0]}x{r['size'][1]}")

    def _open(self):
        from libcamera import Transform
        from picamera2 import Picamera2
        cam = Picamera2(self.cfg.camera_num, tuning=make_tuning(self.cfg))
        try:
            raw = {"size": rawmod.SIZE}                # tam gorus acili 2x2 binning, 12 bit
            if self.raw_on:
                raw["format"] = "SBGGR12"              # paketsiz: her piksel 16 bitte
            cam.configure(cam.create_video_configuration(
                main={"size": (W, H), "format": "YUV420"},
                raw=raw,
                buffer_count=4,                        # varsayilan 6: ayar degisikligi ~130 ms daha gec isler
                transform=Transform(hflip=self.cfg.hflip, vflip=self.cfg.vflip),
                controls={"FrameDurationLimits": frame_limits(self.cfg)},
            ))
            self._layout(cam)
            cam.start()
            crop = square_crop(cam, self.log, self.cfg.camera_timeout)
            if crop:
                cam.set_controls({"ScalerCrop": crop})
                self.log(f"kirpma: {crop}")
        except Exception:
            try:
                cam.close()
            except Exception:
                pass
            raise
        self.cam = cam

    def set_motion(self, on):
        """bas hareketi: pozlamayi motion_ms'e sabitler / yine otomatige birakir (kazanc hep otomatik).
        Yalniz ham veride (parlaklik farki orada telafi edilir) ve yalniz otomatik pozlama daha
        uzunken. Hareket surerken isik acilirsa (kazanc dibe inerse) pozlamayi birakir."""
        if self.cam is None:
            return
        short = self.cfg.motion_ms * 1000
        if self.motion:
            on = on and not (self._exp <= 1.1 * short and self._gain < 2.0)
        else:
            on = on and self.raw_on and self._exp > 1.1 * short
        if on != self.motion:
            self.cam.set_controls({"ExposureTime": short if on else 0})
            self.motion = on
            self._settle = 0 if on else 30

    def set_long(self, on):
        """karanlikta kafa duruyorken core_long_ms pozlama; kare hizi da ona iner. Yalniz 0.6 cekirdegiyle (linear):
        pozlama farkini o hesaba katar"""
        if self.cam is None:
            return
        on = bool(on and self.raw_on and self.linear and not self.motion)
        if on != self.slow:
            us = self.cfg.core_long_ms * 1000
            self.cam.set_controls({"FrameDurationLimits": (us, us) if on else frame_limits(self.cfg), "ExposureTime": us if on else 0})
            self.slow = on

    def _scale(self):
        """kisa pozlamadaki isik kaybinin telafisi; en fazla uzun/kisa pozlama orani"""
        eg = self._exp * self._gain
        if not eg or not self._long:
            self._long = eg
            return 1.0
        if not self.motion:
            if self._settle == 0 or eg >= 0.95 * self._long:
                self._long, self._settle = eg, 0
                return 1.0
            self._settle -= 1
        return min(1000.0 / self.cfg.min_fps / self.cfg.motion_ms, max(1.0, self._long / eg))

    def read(self, timeout=2.0):
        job = self.cam.capture_request(wait=False)
        try:
            req = self.cam.wait(job, timeout=timeout)
        except TypeError:                              # zaman asimi desteklemeyen eski picamera2
            req = self.cam.wait(job)
        if req is None:
            raise TimeoutError("kameradan kare gelmedi")
        self.t_got = time.monotonic()
        try:
            md = req.get_metadata()
            self._exp, self._gain = md.get("ExposureTime", 0), md.get("AnalogueGain", 1.0)
            y, self.scale = None, 1.0
            if self.raw_on:
                try:
                    self.scale = self._scale()
                    y = rawmod.from_request(req, self.scale, self.linear, self.shift, self._check, (self.cfg.dx, self.cfg.dy))
                    self._check = False
                except Exception as e:
                    self._raw_off(e)
            if y is None:
                y = req.make_array("main")[:H, :W].copy()   # YUV420'nin Y duzlemi (satir adimi dolgulu)
        finally:
            req.release()
        self.t_ready = time.monotonic()
        return y, md

    def close(self):
        if self.cam is None:
            return
        # zaman asimina ugrayan is picamera2 kuyrugunun basinda kalir; temizlenmezse stop() sonsuza
        # kadar bekler (kablo temassizliginda donma). cancel_all_and_flush tam bu durum icin var.
        fns = [getattr(self.cam, "cancel_all_and_flush", None), self.cam.stop, self.cam.close]
        for fn in (f for f in fns if f is not None):
            try:
                fn()
            except Exception:
                pass
        self.cam = None
        self.motion = self.slow = False                        # yeniden acilan kamera normal tabloyla baslar
