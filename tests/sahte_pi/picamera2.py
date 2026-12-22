"""Pi'siz picamera2: gercek zamanli kare akisi, Pi 4 ya da Pi 5 (SAHTE_PI=5) ham bicimi. Yalniz nvg'nin kullandigi kadari.
Bozukluklar: SAHTE_KOPUK=<sn> o andan sonra kamera kare vermez; SAHTE_TITREK=1 her 20. kareyi atlar"""
import os
import time

import numpy as np

PI5, N = os.environ.get("SAHTE_PI") == "5", 8
_T0 = time.monotonic()


def _boot_ns():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME) if hasattr(time, "CLOCK_BOOTTIME") else time.monotonic_ns()


def _frames():
    rng, (y, x) = np.random.default_rng(0), np.mgrid[:1520, :2028]
    s = 6 + 5 * np.sin(x / 90) * np.cos(y / 70) + 14 * (((x // 160) + (y // 160)) % 2)
    out = [np.clip(257 + s + rng.normal(0, 8, s.shape, ), 0, 4095).astype("<u2") for _ in range(N)]
    return [f << 4 for f in out] if PI5 else out


class Request:
    def __init__(self, cam, n, ts):
        self.cam, self.n, self.ts = cam, n, ts

    def make_array(self, name):
        return np.full((360, 256), 60, np.uint8) if name == "main" else self.cam.raw[self.n % N].view(np.uint8)

    def get_metadata(self):
        c = self.cam
        us = c.exp or 1_000_000 * c.period
        return {"ExposureTime": int(us), "AnalogueGain": 22.26, "SensorTimestamp": self.ts, "FrameDuration": int(1e6 * c.period), "Lux": .2, "DigitalGain": 1.0}

    def release(self):
        pass


class MappedArray:
    def __init__(self, req, name, write=True):
        self.array = req.make_array(name)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


class Picamera2:
    raw = None

    def __init__(self, camera_num=0, tuning=None):
        self.num, self.tuning, self.exp, self.period, self.last, self.log = camera_num, tuning, 0, 1 / 15, -1, []
        if Picamera2.raw is None:
            Picamera2.raw = _frames()

    @staticmethod
    def load_tuning_file(name):
        return {"algorithms": [{"rpi.agc": {"channels": [{"exposure_modes": {}}]}}]}

    @staticmethod
    def find_tuning_algo(t, name):
        return next(a[name] for a in t["algorithms"] if name in a)

    def create_video_configuration(self, **k):
        return k

    def configure(self, c):
        self.config = {**c, "raw": {**c["raw"], "format": c["raw"].get("format", "BGGR_PISP_COMP1" if PI5 else "SBGGR12_CSI2P")}}
        if PI5 and self.config["raw"]["format"] == "SBGGR12":
            self.config["raw"]["format"] = "SBGGR16"
        self.period = c["controls"]["FrameDurationLimits"][1] / 1e6                 # karanlik: en uzun kare

    def camera_configuration(self):
        return self.config

    def start(self):
        self.t0 = time.monotonic()

    def capture_metadata(self, wait=None):
        return {"ScalerCrop": (0, 0, 4056, 3040)}

    def set_controls(self, c):
        self.log.append(c)
        if c.get("ExposureTime"):
            self.exp = c["ExposureTime"]
        if "FrameDurationLimits" in c:
            self.period = c["FrameDurationLimits"][1] / 1e6

    def capture_request(self, wait=False):
        return "is"

    def wait(self, job, timeout=None):
        if os.environ.get("SAHTE_KOPUK") and time.monotonic() - _T0 > float(os.environ["SAHTE_KOPUK"]):
            time.sleep(min(timeout or 1, .3))
            raise TimeoutError("kare yok")
        read = .02                                                                  # kare okunurken gecen sure
        n = max(int((time.monotonic() - self.t0 - read) / self.period), self.last + 1)
        if os.environ.get("SAHTE_TITREK") and n % 20 == 0:
            n += 1
        time.sleep(max(0.0, self.t0 + n * self.period + read - time.monotonic()))
        self.last = n
        return Request(self, n, _boot_ns() - int((time.monotonic() - self.t0 - n * self.period) * 1e9))

    def cancel_all_and_flush(self):
        pass

    stop = close = cancel_all_and_flush
