"""Raspberry Pi HQ kamera (IMX477): AE tablosu genisletme, kare kirpma, zaman asimli kare okuma."""
import os

os.environ.setdefault("LIBCAMERA_LOG_LEVELS", "*:ERROR")

W = H = 240


def make_tuning(cfg):
    """AE tablosu: 1/fps pozlama ve 16x analog kazanca kadar hazir tabloyla ayni; o tavana
    gelince once pozlama 1/min_fps'e uzar (kare hizi duser), sonra analog kazanc sensor sinirina."""
    from picamera2 import Picamera2
    t = Picamera2.load_tuning_file("imx477.json")
    agc = Picamera2.find_tuning_algo(t, "rpi.agc")
    for ch in agc.get("channels", [agc]):
        ch["exposure_modes"]["normal"] = {
            "shutter": [100, 10000, 30000, 1_000_000 // cfg.fps, 1_000_000 // cfg.min_fps],
            "gain": [1.0, 2.0, 4.0, 16.0, cfg.max_analog],
        }
    return t


def frame_limits(cfg):
    """kare suresi araligi (us): aydinlikta fps, karanlikta min_fps"""
    return (1_000_000 // cfg.fps, 1_000_000 // cfg.min_fps)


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
    """kameradan 240x240 Y (parlaklik) karesi; kare gelmezse TimeoutError.
    factory: testler icin sahte kamera ureten fonksiyon."""

    def __init__(self, cfg, log=print, factory=None):
        self.cfg, self.log, self._factory = cfg, log, factory
        self.cam = None

    @property
    def is_open(self):
        return self.cam is not None

    def open(self):
        if self._factory is not None:
            self.cam = self._factory()
            return
        from libcamera import Transform
        from picamera2 import Picamera2
        cam = Picamera2(tuning=make_tuning(self.cfg))
        try:
            cam.configure(cam.create_video_configuration(
                main={"size": (W, H), "format": "YUV420"},
                raw={"size": (2028, 1520)},            # tam gorus acili 2x2 binning, 12 bit
                transform=Transform(hflip=self.cfg.hflip, vflip=self.cfg.vflip),
                controls={"FrameDurationLimits": frame_limits(self.cfg)},
            ))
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

    def read(self, timeout=2.0):
        job = self.cam.capture_request(wait=False)
        try:
            req = self.cam.wait(job, timeout=timeout)
        except TypeError:                              # zaman asimi desteklemeyen eski picamera2
            req = self.cam.wait(job)
        if req is None:
            raise TimeoutError("kameradan kare gelmedi")
        try:
            y = req.make_array("main")[:H, :W].copy()   # YUV420'nin Y duzlemi (satir adimi dolgulu)
            md = req.get_metadata()
        finally:
            req.release()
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
