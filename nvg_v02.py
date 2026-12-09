#!/usr/bin/env python3
# nvg_v02.py - HQ kamera (IMX477) -> Waveshare 1.28" GC9A01 gece gorus masa testi
# Pi 4 ve Pi Zero 2 W'de ayni calisir.
#
# Kablolama (40 pinlik header, fiziksel pin numarasi):
#   VCC -> pin 1  (3V3)      GND -> pin 6
#   DIN -> pin 19 (GPIO10)   CLK -> pin 23 (GPIO11)
#   CS  -> pin 24 (GPIO8)    DC  -> pin 22 (GPIO25)
#   RST -> pin 13 (GPIO27)   BL  -> pin 12 (GPIO18)
#
# Kurulum:
#   sudo raspi-config nonint do_spi 0
#   sudo apt install -y python3-picamera2 python3-spidev python3-numpy python3-gpiozero
#   rpicam-hello --list-cameras      # imx477 gorunmeli (eski sistemde: libcamera-hello)
#   python3 nvg_v02.py               # Ctrl+C ile cik; onizleme: http://<pi-ip>:8000

import os
import time

os.environ.setdefault("LIBCAMERA_LOG_LEVELS", "*:ERROR")

import signal
import threading
from http import server

import numpy as np
import simplejpeg
import spidev
from numpy.lib.stride_tricks import sliding_window_view
from gpiozero import DigitalOutputDevice
from libcamera import Transform
from picamera2 import Picamera2

# ---- ayarlar ----
SPI_HZ = 40_000_000   # goruntu bozuk/cizgili gelirse 24_000_000 yap
PIN_DC, PIN_RST, PIN_BL = 25, 27, 18
FPS = 20              # normal kare hizi; ekran ~21 FPS'de sinirli
MIN_FPS = 15          # en karanlikta pozlama 1/MIN_FPS'e (66 ms) uzar, kare hizi buna duser
MAX_ANALOG = 22.26    # IMX477'nin en yuksek analog kazanci (hazir AE tablosu 16x'te durur)
GAMMA = 0.8           # 1'den kucuk = karanlik bolgeleri acar
AUTO_GAIN = True      # karanlikta goruntuyu otomatik gerer (dijital kazanc)
MAX_GAIN = 16.0       # germe ust siniri; 8'den 16'ya 8 Ara 2026 (ton duzeltmesiyle basamaklanmiyor)
DENOISE = 0.5         # zamansal gurultu azaltma: 0 kapali, 1'e yakin = daha guclu ama iz birakir
ROW_FIX = True        # yatay cizgi (satir) gurultusunu duzelt; sadece germe ROW_FIX_GAIN'i asinca
ROW_FIX_GAIN = 3.0
DEEP_DARK = True      # sahne MAX_GAIN'den fazla germe isterse derin karanlik moduna gec:
DEEP_DENOISE = 0.8    #   daha guclu zamansal ortalama (hareket edince daha cok iz)
DEEP_BOX = 3          #   3x3 yumusatma (gurultu ~3 kat azalir, goruntu biraz yumusar)
DEEP_MAX_GAIN = 64.0  #   germe tavani
WEB_PREVIEW = True    # ekranin aynisini http://<pi-ip>:8000 adresinden goster
RECORD_SEC = float(os.environ.get("NVG_KAYIT", "0"))   # >0: bu kadar saniyede bir ekran
                      # goruntusu + durum satiri ~/nvg_kayit/<oturum>/ altina (saha testi icin)
MODE = "green"        # "green" (yesil fosfor) veya "white" (beyaz fosfor)
ROTATE = 0            # 0, 90, 180, 270 - ekran montajina gore
HFLIP = False         # goruntu aynaliysa True
VFLIP = False         # goruntu bas asagiysa True
W = H = 240
LUT_SCALE = 16                 # gurultu azaltma birikimi 1/16 seviye hassasiyetle LUT'a girer
LUT_N = 256 * LUT_SCALE        # 4096 girisli LUT


class GC9A01:
    def __init__(self):
        self.dc = DigitalOutputDevice(PIN_DC)
        self.rst = DigitalOutputDevice(PIN_RST, initial_value=True)
        self.bl = DigitalOutputDevice(PIN_BL)
        self.spi = spidev.SpiDev()
        self.spi.open(0, 0)            # SPI0, CE0 (pin 24)
        self.spi.max_speed_hz = SPI_HZ
        self.spi.mode = 0
        self._reset()
        self._init()
        self.bl.on()

    def cmd(self, c, *data):
        self.dc.off()
        self.spi.writebytes([c])
        if data:
            self.dc.on()
            self.spi.writebytes(list(data))

    def _reset(self):
        self.rst.on()
        time.sleep(0.01)
        self.rst.off()
        time.sleep(0.01)
        self.rst.on()
        time.sleep(0.12)

    def _init(self):
        # Waveshare 1.28" GC9A01 baslatma dizisi
        c = self.cmd
        c(0xEF); c(0xEB, 0x14); c(0xFE); c(0xEF); c(0xEB, 0x14)
        c(0x84, 0x40); c(0x85, 0xFF); c(0x86, 0xFF); c(0x87, 0xFF)
        c(0x88, 0x0A); c(0x89, 0x21); c(0x8A, 0x00); c(0x8B, 0x80)
        c(0x8C, 0x01); c(0x8D, 0x01); c(0x8E, 0xFF); c(0x8F, 0xFF)
        c(0xB6, 0x00, 0x20)
        c(0x36, 0x08)
        c(0x3A, 0x05)                  # RGB565
        c(0x90, 0x08, 0x08, 0x08, 0x08)
        c(0xBD, 0x06); c(0xBC, 0x00)
        c(0xFF, 0x60, 0x01, 0x04)
        c(0xC3, 0x13); c(0xC4, 0x13); c(0xC9, 0x22)
        c(0xBE, 0x11)
        c(0xE1, 0x10, 0x0E)
        c(0xDF, 0x21, 0x0C, 0x02)
        c(0xF0, 0x45, 0x09, 0x08, 0x08, 0x26, 0x2A)
        c(0xF1, 0x43, 0x70, 0x72, 0x36, 0x37, 0x6F)
        c(0xF2, 0x45, 0x09, 0x08, 0x08, 0x26, 0x2A)
        c(0xF3, 0x43, 0x70, 0x72, 0x36, 0x37, 0x6F)
        c(0xED, 0x1B, 0x0B)
        c(0xAE, 0x77)
        c(0xCD, 0x63)
        c(0x70, 0x07, 0x07, 0x04, 0x0E, 0x0F, 0x09, 0x07, 0x08, 0x03)
        c(0xE8, 0x34)
        c(0x62, 0x18, 0x0D, 0x71, 0xED, 0x70, 0x70,
                0x18, 0x0F, 0x71, 0xEF, 0x70, 0x70)
        c(0x63, 0x18, 0x11, 0x71, 0xF1, 0x70, 0x70,
                0x18, 0x13, 0x71, 0xF3, 0x70, 0x70)
        c(0x64, 0x28, 0x29, 0xF1, 0x01, 0xF1, 0x00, 0x07)
        c(0x66, 0x3C, 0x00, 0xCD, 0x67, 0x45, 0x45, 0x10, 0x00, 0x00, 0x00)
        c(0x67, 0x00, 0x3C, 0x00, 0x00, 0x00, 0x01, 0x54, 0x10, 0x32, 0x98)
        c(0x74, 0x10, 0x85, 0x80, 0x00, 0x00, 0x4E, 0x00)
        c(0x98, 0x3E, 0x07)
        c(0x35)                        # tearing effect on
        c(0x21)                        # inversion on (IPS panel)
        c(0x11)                        # sleep out
        time.sleep(0.12)
        c(0x29)                        # display on
        time.sleep(0.02)

    def frame(self, buf):
        self.cmd(0x2A, 0x00, 0x00, 0x00, W - 1)
        self.cmd(0x2B, 0x00, 0x00, 0x00, H - 1)
        self.cmd(0x2C)
        self.dc.on()
        self.spi.writebytes2(buf)

    def fill(self, color565):
        self.frame(np.full(W * H, color565, dtype=">u2").tobytes())

    def close(self):
        self.bl.off()
        self.spi.close()


def build_luts(gain=1.0, black=0.0):
    """parlaklik (Y * LUT_SCALE, 0..4095) -> ekran icin RGB565 (big-endian) ve onizleme icin RGB888.
    Onizleme 565 degerlerinden geri acilir; ekrandaki tonlarin birebir aynisini gosterir."""
    yv = np.arange(LUT_N) / LUT_SCALE
    x = np.clip((yv - black) * gain, 0, 255) / 255.0
    v = x ** GAMMA                     # 0..1
    if MODE == "white":
        r = g = b = v
    else:                              # P43 benzeri sari-yesil
        r, g, b = v * 0.35, v, v * 0.10
    r5 = np.round(r * 31).astype(np.uint16)
    g6 = np.round(g * 63).astype(np.uint16)
    b5 = np.round(b * 31).astype(np.uint16)
    lut565 = ((r5 << 11) | (g6 << 5) | b5).astype(">u2")
    lut_rgb = np.stack([r5 * 255 // 31, g6 * 255 // 63, b5 * 255 // 31], axis=1).astype(np.uint8)
    return lut565, lut_rgb


class Preview:
    """ekrana giden goruntunun aynisini tarayicida gosterir"""
    PAGE = b"""<html><head><title>NVG ekran</title></head>
<body style="margin:0;background:#000;color:#0f0;font-family:monospace">
<img id="i" style="width:480px;height:480px;border-radius:50%;image-rendering:pixelated">
<pre id="m" style="font-size:18px"></pre>
<script>
const i=document.getElementById('i'), m=document.getElementById('m');
function tick(){ i.src='snap.jpg?'+Date.now(); fetch('meta').then(r=>r.text()).then(t=>m.textContent=t); }
i.onload=()=>setTimeout(tick,150); i.onerror=()=>setTimeout(tick,1000); tick();
</script></body></html>"""

    def __init__(self, port=8000):
        self.rgb = None
        self.meta = "bekleniyor..."
        outer = self

        class Handler(server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.startswith("/snap.jpg") and outer.rgb is not None:
                    body, ctype = simplejpeg.encode_jpeg(outer.rgb, quality=85), "image/jpeg"
                elif self.path == "/meta":
                    body, ctype = outer.meta.encode(), "text/plain; charset=utf-8"
                elif self.path in ("/", "/index.html"):
                    body, ctype = outer.PAGE, "text/html"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        srv = server.ThreadingHTTPServer(("", port), Handler)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()


def row_fix(y, k=11):
    """yatay cizgi gurultusu: her satirin ortalamasini komsu satirlarin medyanina ceker.
    Satir kaymalari her karede degistigi icin kare kare duzeltilir. Medyan suzgec gercek
    yatay kenarlari korur. Satir medyani tam sayi ciktigi icin ortalama kullanilir."""
    rm = y.mean(axis=1)
    trend = np.median(sliding_window_view(np.pad(rm, k // 2, mode="edge"), k), axis=1)
    return y - (rm - trend)[:, None]


def box_blur(y, n):
    """n x n kutu ortalamasi, ayni boyutta (kenarlar tekrarlanir)"""
    r = n // 2
    p = np.pad(y, r, mode="edge")
    h = sum(p[:, i:i + W] for i in range(n))
    return sum(h[i:i + H] for i in range(n)) / (n * n)


def make_tuning():
    """AE tablosu: 1/FPS pozlama ve 16x analog kazanca kadar hazir tabloyla ayni. Sadece o
    tavana gelince once pozlama 1/MIN_FPS'e uzar (kare hizi duser), sonra analog kazanc
    sensor sinirina cikar. Aydinlikta davranis degismez."""
    t = Picamera2.load_tuning_file("imx477.json")
    agc = Picamera2.find_tuning_algo(t, "rpi.agc")
    for ch in agc.get("channels", [agc]):
        ch["exposure_modes"]["normal"] = {
            "shutter": [100, 10000, 30000, 1_000_000 // FPS, 1_000_000 // MIN_FPS],
            "gain": [1.0, 2.0, 4.0, 16.0, MAX_ANALOG],
        }
    return t


def frame_limits():
    """kare suresi araligi (us): aydinlikta FPS, karanlikta MIN_FPS"""
    return (1_000_000 // FPS, 1_000_000 // MIN_FPS)


def square_crop(cam):
    """aktif alanin ortasindan kare kirpma; picamera2 surum farklarina dayanikli"""
    try:
        x, y, w, h = cam.capture_metadata()["ScalerCrop"]
    except Exception as e:
        print("kirpma okunamadi, varsayilan kullaniliyor:", e)
        return None
    side = min(w, h)
    return (x + (w - side) // 2, y + (h - side) // 2, side, side)


def _stop(*_):
    raise KeyboardInterrupt


def record_dir():
    """~/nvg_kayit/001, 002, ... (Pi'de saat pili yok; disarida saat kayabilir, sira numarasi kaymaz)"""
    base = os.path.expanduser("~/nvg_kayit")
    os.makedirs(base, exist_ok=True)
    nums = [int(d) for d in os.listdir(base) if d.isdigit()]
    path = os.path.join(base, f"{max(nums, default=0) + 1:03d}")
    os.makedirs(path)
    return path


def main():
    # arka planda/systemd ile calisirken de Ctrl+C ve kill (SIGTERM) temiz kapatsin
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    lut565, lut_rgb = build_luts()
    lcd = GC9A01()
    lcd.fill(0x07E0)                   # 1 sn tam yesil: ekran kablolamasi dogru mu
    time.sleep(1)
    lcd.fill(0x0000)
    preview = Preview() if WEB_PREVIEW else None
    cam = None
    try:
        cam = Picamera2(tuning=make_tuning())
        cfg = cam.create_video_configuration(
            main={"size": (W, H), "format": "YUV420"},
            raw={"size": (2028, 1520)},    # tam gorus acili 2x2 binning modu
            transform=Transform(hflip=HFLIP, vflip=VFLIP),
            controls={"FrameDurationLimits": frame_limits()},
        )
        cam.configure(cfg)
        cam.start()
        crop = square_crop(cam)        # 6 mm lensle ~43 derece dikey
        if crop:
            cam.set_controls({"ScalerCrop": crop})
            print("kirpma:", crop)

        acc, gain, black, deep = None, 1.0, 0.0, False
        k_lo, k_hi = int(W * H * 0.01), int(W * H * 0.995)
        n = 0
        t0, c0 = time.time(), time.process_time()
        line = "bekleniyor..."
        rec, rec_n, t_start = None, 0, time.monotonic()
        if RECORD_SEC > 0:
            rec = record_dir()
            t_rec = t_start
            print("kayit:", rec, flush=True)
        while True:
            req = cam.capture_request()
            try:
                y = req.make_array("main")[:H, :W].astype(np.float32)   # parlaklik duzlemi (kopya)
                md = req.get_metadata()
            finally:
                req.release()

            if ROW_FIX and gain > ROW_FIX_GAIN:
                y = row_fix(y)
            if deep:
                y = box_blur(y, DEEP_BOX)
            den = DEEP_DENOISE if deep else DENOISE
            if den > 0:                # ust uste karelerin ortalamasi: gurultuyu azaltir
                if acc is None:
                    acc = y
                else:
                    acc += (1.0 - den) * (y - acc)
                y = acc
            # kesirli kismi atma: 1/16 seviye hassasiyetle LUT'a ver, germe yuksekken
            # goruntu birkac tonlu ve basamakli kalmasin
            idx = np.clip(y * LUT_SCALE, 0, LUT_N - 1).astype(np.uint16)

            if AUTO_GAIN and n % 5 == 0:   # en parlak %0.5'i beyaza, en karanlik %1'i siyaha ger
                p = np.partition(idx.ravel(), (k_lo, k_hi))
                lo, hi = p[k_lo] / LUT_SCALE, p[k_hi] / LUT_SCALE
                need = 235.0 / max(hi - lo, 1.0)
                if DEEP_DARK:          # derin modda gereken germe daha yuksek cikar; geri donus 8x altinda
                    if not deep and need > MAX_GAIN:
                        deep = True
                    elif deep and need < MAX_GAIN / 2:
                        deep = False
                target = min(DEEP_MAX_GAIN if deep else MAX_GAIN, max(1.0, need))
                gain += 0.3 * (target - gain)          # yumusak gecis, titreme olmasin
                black += 0.3 * (lo - black)
                lut565, lut_rgb = build_luts(gain, black)

            if ROTATE:
                idx = np.rot90(idx, ROTATE // 90)
            lcd.frame(lut565[idx].tobytes())
            n += 1

            if preview is not None and n % 3 == 0:
                preview.rgb = lut_rgb[idx]
            if n % 40 == 0:            # son 40 karenin FPS'i ve bu surecin CPU kullanimi
                t1, c1 = time.time(), time.process_time()
                fps, cpu = 40 / (t1 - t0), 100 * (c1 - c0) / (t1 - t0)
                t0, c0 = t1, c1
                line = (f"{fps:.1f} FPS | CPU %{cpu:.0f} | "
                        f"pozlama {md.get('ExposureTime', 0) / 1000:.0f} ms | "
                        f"analog {md.get('AnalogueGain', 0):.1f}x | "
                        f"ISP dijital {md.get('DigitalGain', 0):.2f}x | "
                        f"lux {md.get('Lux', 0):.1f} | germe {gain:.1f}x"
                        + (" | DERIN KARANLIK" if deep else ""))
                print(line, flush=True)
                if preview is not None:
                    preview.meta = line
            if rec is not None and time.monotonic() - t_rec >= RECORD_SEC:
                t_rec = time.monotonic()
                rec_n += 1
                with open(os.path.join(rec, f"{rec_n:05d}.jpg"), "wb") as f:
                    f.write(simplejpeg.encode_jpeg(lut_rgb[idx], quality=90))
                with open(os.path.join(rec, "log.txt"), "a") as f:
                    f.write(f"{rec_n:05d} t+{t_rec - t_start:.0f}s {time.strftime('%H:%M:%S')} | {line}\n")
    except KeyboardInterrupt:
        pass
    finally:
        if cam is not None:
            cam.stop()
        lcd.close()


if __name__ == "__main__":
    main()
