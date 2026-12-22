#!/usr/bin/env python3
"""Ham egitim kaydi. Dogrudan degil tools/ham_veri.sh ile calistir (goruntuyu durdurup geri acar).

  tools/ham_veri.sh kapak        lens KAPALI: karanlik kare haritasi (~2 dk)
  tools/ham_veri.sh sahne 5      5 farkli yer; aralarda kamerayi tasiman icin 45 sn bekler
  gezi modu (bilgisayarsiz)      ~/nvg_gezi dosyasi varken Pi acilinca kendisi baslar; bak: gezi()

Ekran rengi:  KIRMIZI = kamerayi tasi/yerlestir   YESIL = kayit var, dokunma   SIYAH = bitti
              (gezi modunda MAVI = bu yer tamam, tasiyabilir ya da kapatabilirsin)
Isik yetiyorsa karanligi kisa pozlamayla taklit eder + temiz referans alir; oda zaten karanliksa
oldugu gibi kaydeder. Cikti: ~/nvg_ham/<no>/<seviye>.npz  (planes uint16 (N,4,252,338), ts, meta)
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("LIBCAMERA_LOG_LEVELS", "*:ERROR")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nvg import pipeline as pl  # noqa: E402
from nvg import raw  # noqa: E402
from nvg.config import Config  # noqa: E402

RED, GREEN, DONE, OFF = 0x6000, 0x0300, 0x000C, 0x0000
MAX_GAIN, MIN_US, WAIT = Config.max_analog, 60, 45
PX = raw.BIN * raw.BIN


def levels(exp_us, gain):
    """otomatik pozlamaya gore kaydedilecek seviyeler: (ad, pozlama us, kazanc, kare); None = otomatik"""
    if exp_us >= 60000 and gain >= 16:
        return [("gece66", None, None, 300), ("gece33", 33000, MAX_GAIN, 200)]
    out = [("ref", None, None, 100)]
    for k in (8, 32, 128):
        e = round(exp_us * gain / k / MAX_GAIN)
        if e >= MIN_US:
            out.append((f"k{k}", e, MAX_GAIN, 150))
    return out


def still(first, last):
    """kaydin basi ve sonu ayni yere mi bakiyor (emin olunmazsa sorun sayilmaz)"""
    return pl.find_shift(np.float32(first), np.float32(last)) in (None, (0, 0))


def capped(mean_dn):
    """lens gercekten kapali mi: ortalama karanlik duzeyinde ve hicbir bolge aydinlik degil"""
    return abs(mean_dn.mean() - raw.DARK) < 1.2 and abs(pl.big_blur(np.float32(mean_dn), 31) - mean_dn.mean()).max() < 1.0


def moved(a, b, n=8):
    """iki bakis (n kare ortalamasi, DN) farkli yere mi bakiyor. Gurultuye gore olcer; isik degisimini
    dogrusal uydurmayla, onunden gecenleri medyanla eler. Zifiri karanlikta hareket saymaz."""
    from nvg.memory import vst
    q = [vst(np.maximum(x, -2)).reshape(40, 6, 40, 6).mean(axis=(1, 3)).ravel() for x in (a, b)]
    k = (1.0, float(np.median(q[1] - q[0])))
    d = np.abs(q[1] - np.polyval(k, q[0]))
    if q[0].std() > 0.3:                                   # isik katsayisi; gecen kisi uydurmayi bozmasin
        for _ in range(4):
            fit = d <= 2 * np.median(d) + 1e-6
            k = np.polyfit(q[0][fit], q[1][fit], 1)
            d = np.abs(q[1] - np.polyval(k, q[0]))
    return float(np.median(d)) > 0.15


class Trip:
    """gezi modunun karari: ne zaman kaydedilecek, ekran ne renk"""
    SETTLE, REPEAT, MAX = 10.0, 600.0, 3

    def __init__(self):
        self.still_for, self.since, self.count, self.need = 0.0, 0.0, 0, True

    @property
    def color(self):
        return RED if self.need else DONE

    def update(self, moving, dt):
        """doner: "kaydet" ya da None"""
        self.since += dt
        if moving:
            self.still_for, self.count, self.need = 0.0, 0, True
            return None
        self.still_for += dt
        if self.need and self.still_for >= self.SETTLE:
            return "kaydet"
        if not self.need and self.count < self.MAX and self.since >= self.REPEAT:
            return "kaydet"
        return None

    def recorded(self, why):
        self.since, self.still_for = 0.0, 0.0
        self.need = bool(why)
        self.count += not why


class Cam:
    def __init__(self):
        from picamera2 import MappedArray, Picamera2

        from nvg.camera import frame_limits, make_tuning
        cfg = Config()
        self.map = MappedArray
        self.cam = Picamera2(tuning=make_tuning(cfg))
        self.cam.configure(self.cam.create_video_configuration(
            main={"size": (240, 240), "format": "YUV420"}, raw={"size": raw.SIZE, "format": "SBGGR12"},
            buffer_count=4, controls={"FrameDurationLimits": frame_limits(cfg)}))
        self.shift = raw.shift_of(self.cam.camera_configuration()["raw"]["format"])
        self.cam.start()

    def set(self, exp, gain):
        """None: otomatik. Ayarin kareye yansimasini bekler, son metadata'yi dondurur"""
        self.cam.set_controls({"AeEnable": True, "ExposureTime": 0, "AnalogueGain": 0.0} if exp is None
                              else {"AeEnable": False, "ExposureTime": exp, "AnalogueGain": gain})
        md = {}
        for i in range(60):
            md = self.cam.capture_metadata()
            if exp is None and i >= 45:
                break
            if exp is not None and i >= 3 and abs(md["ExposureTime"] - exp) <= max(40, 0.05 * exp):
                break
        return md

    def frames(self, n):
        """n kare (planes), zaman damgasi (sn), metadata"""
        for _ in range(n):
            req = self.cam.capture_request()
            try:
                with self.map(req, "raw", write=False) as m:
                    p = raw.planes(raw.as_bayer(m.array), self.shift)
                md = req.get_metadata()
            finally:
                req.release()
            yield p, md["SensorTimestamp"] / 1e9, md

    def close(self):
        self.cam.stop()
        self.cam.close()


def meta_of(md, **extra):
    return np.array(json.dumps({"exposure_us": md["ExposureTime"], "analog": md["AnalogueGain"],
                                "lux": md.get("Lux"), "sicaklik": md.get("SensorTemperature"), **extra}))


def scene(cam, out):
    """bir yer: butun seviyeler; sorun yoksa "", varsa nedeni"""
    md = cam.set(None, None)
    light = md["ExposureTime"] * md["AnalogueGain"]
    changed = lambda m: not 0.7 < m["ExposureTime"] * m["AnalogueGain"] / light < 1.4      # noqa: E731
    print(f"  otomatik {md['ExposureTime']} us x {md['AnalogueGain']:.1f}, lux {md['Lux']:.2f}", flush=True)
    ok, first = True, None
    for name, exp, gain, n in levels(md["ExposureTime"], md["AnalogueGain"]):
        if exp is None and changed(cam.set(None, None)):
            return "isik degisti"
        if exp is not None:
            cam.set(exp, gain)
        buf, ts = np.empty((n, 4) + raw.P_SHAPE, np.uint16), np.empty(n)
        for i, (p, t, md) in enumerate(cam.frames(n)):
            buf[i], ts[i] = p, t
        mean = lambda a: raw.planes_to_sums(a).mean(axis=0) / PX          # noqa: E731
        a, b = mean(buf[:30]), mean(buf[-30:])
        first = a if first is None else first
        ok &= still(a, b) and still(first, b)
        np.savez(out / f"{name}.npz", planes=buf, ts=ts, meta=meta_of(md, seviye=name))
        print(f"  {name}: {n} kare, {md['ExposureTime']} us x {md['AnalogueGain']:.1f}, "
              f"isaret {b.mean() - raw.DARK:.2f} DN, {1 / np.median(np.diff(ts)):.0f} FPS", flush=True)
    if changed(cam.set(None, None)):
        return "isik degisti"
    return "" if ok else "kamera oynadi"


def dark(cam, out, n=1000):
    """lens kapali: 66 ve 33 ms icin ortalama harita ve piksel gurultusu"""
    for name, exp in (("karanlik66", 66000), ("karanlik33", 33000)):
        cam.set(exp, MAX_GAIN)
        s = np.zeros((4,) + raw.P_SHAPE)
        half, sq = s.copy(), s.copy()
        for i, (p, _, md) in enumerate(cam.frames(n)):
            s += p
            sq += p.astype(np.float64) ** 2
            if i == 29 and not capped(raw.planes_to_sums(s[None] / 30)[0] / PX):
                print("  LENS KAPALI DEGIL: isik giriyor. Kapagi/siyah bandi sikica kapatip tekrar dene.", flush=True)
                return False
            if i == n // 2 - 1:
                half = s.copy()
        m = s / n
        a, b = half / (n // 2), (s - half) / (n - n // 2)
        c = lambda v: (lambda x: x - pl.big_blur(x, 31))(np.float32(v.sum(axis=0)[:, :336] / PX))  # noqa: E731
        fp = float(np.cov(c(a).ravel(), c(b).ravel())[0, 1])              # iki yariya ortak: gercek sabit desen
        np.savez(out / f"{name}.npz", mean=np.float32(m), std=np.float32(np.sqrt(np.maximum(sq / n - m * m, 0))),
                 n=n, meta=meta_of(md, seviye=name))
        print(f"  {name}: {n} kare, duzey {m.sum(axis=0).mean() / PX:.2f} DN, sabit desen {max(fp, 0) ** .5:.3f} DN", flush=True)
    return True


def gezi(cam, lcd, base, log=lambda m: print(m, flush=True)):
    """Bilgisayarsiz: kamerayi birak, 10 sn durunca kaydeder (yesil), bitince mavi yanar. Tasiyinca
    kirmizi olur ve yeni yeri bekler. Ayni yerde kalirsa 10 dk'da bir, en fazla 3 kayit.
    Lens kapaliyken (bir kez) karanlik haritasini alir. ~/nvg_gezi silinince cikar."""
    from nvg.recorder import make_session_dir
    trip, last, t0, capped_for, cap_done, shown = Trip(), None, time.monotonic(), 0.0, False, None
    cam.set(None, None)
    while (Path.home() / "nvg_gezi").exists():
        buf = np.array([raw.planes_to_sums(p) for p, _, _ in cam.frames(8)], np.float32).mean(axis=0) / PX
        now = time.monotonic()
        dt, t0 = now - t0, now
        view = buf - raw.DARK
        capped_for = capped_for + dt if capped(buf) else 0.0
        if capped_for > 8 and not cap_done:
            out = make_session_dir(base)
            log(f"{out} kapak: karanlik haritasi")
            lcd.fill(GREEN)
            cap_done = dark(cam, out)
            cam.set(None, None)
            os.sync()
            shown, last, capped_for = None, None, 0.0
            lcd.fill(DONE if cap_done else RED)
            time.sleep(5)
            t0 = time.monotonic()
            continue
        todo = trip.update(last is not None and moved(last, view), dt)
        last = view
        if capped_for:                                     # lens kapali: sahne kaydi alma
            todo = None
        if trip.color != shown:
            shown = trip.color
            lcd.fill(shown)
        if todo is None:
            continue
        if shutil.disk_usage(base).free < 5e9:
            log("SD kartta yer kalmadi")
            return
        out = make_session_dir(base)
        log(f"{out} {time.strftime('%H:%M')}")
        lcd.fill(GREEN)
        why = scene(cam, out)
        if why:
            log(f"  GECERSIZ: {why}")
            (out / "GECERSIZ").write_text(why)
        os.sync()                                          # kirmizi/mavi ekranda fis cekilebilsin
        trip.recorded(why)
        shown, t0 = None, time.monotonic()


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "sahne"
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    if mode not in ("kapak", "sahne", "gezi"):
        raise SystemExit(__doc__)
    from nvg.display import GC9A01
    from nvg.recorder import make_session_dir
    cfg = Config()
    lcd = GC9A01(cfg.spi_hz, cfg.pin_dc, cfg.pin_rst, cfg.pin_bl, 0.5)
    cam, code = None, 0
    try:
        cam = Cam()
        if mode == "gezi":
            base = Path.home() / "nvg_ham"
            base.mkdir(exist_ok=True)
            gezi(cam, lcd, base)
            return 0
        for i in range(count if mode == "sahne" else 1):
            out = make_session_dir(Path.home() / "nvg_ham")
            print(f"{out} ({i + 1}/{count})", flush=True)
            if i > 0:
                lcd.fill(RED)
                time.sleep(WAIT)
            lcd.fill(GREEN)
            if mode == "kapak":
                ok = dark(cam, out)
            else:
                for trial in range(3):
                    why = scene(cam, out)
                    if why != "isik degisti":
                        break
                    print("  isik degisti; bastan aliniyor (isiga dokunma)", flush=True)
                ok = not why
                if why:
                    print(f"  UYARI: {why}; bu yeri tekrarla.", flush=True)
                    (out / "GECERSIZ").write_text(why)
            code |= not ok
        print("BITTI" if not code else "BITTI (uyari var, yukari bak)", flush=True)
    finally:
        lcd.fill(OFF)
        if cam is not None:
            cam.close()
        lcd.close()
    return int(code)


if __name__ == "__main__":
    sys.exit(main())
