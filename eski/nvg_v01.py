#!/usr/bin/env python3
# nvg_v01.py - HQ kamera (IMX477) -> Waveshare 1.28" GC9A01 gece gorus masa testi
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
#   python3 nvg_v01.py               # Ctrl+C ile cik

import os
import time

os.environ.setdefault("LIBCAMERA_LOG_LEVELS", "*:ERROR")

import numpy as np
import spidev
from gpiozero import DigitalOutputDevice
from libcamera import Transform
from picamera2 import Picamera2

# ---- ayarlar ----
SPI_HZ = 40_000_000   # goruntu bozuk/cizgili gelirse 24_000_000 yap
PIN_DC, PIN_RST, PIN_BL = 25, 27, 18
FPS = 30              # pozlama en fazla 1/FPS saniye olur
GAMMA = 0.8           # 1'den kucuk = karanlik bolgeleri acar
MODE = "green"        # "green" (yesil fosfor) veya "white" (beyaz fosfor)
ROTATE = 0            # 0, 90, 180, 270 - ekran montajina gore
HFLIP = False         # goruntu aynaliysa True
VFLIP = False         # goruntu bas asagiysa True
W = H = 240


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


def build_lut():
    """parlaklik (Y, 0-255) -> RGB565, big-endian; gamma ve renk tek tabloda"""
    v = (np.arange(256) / 255.0) ** GAMMA * 255.0
    if MODE == "white":
        r = g = b = v
    else:                              # P43 benzeri sari-yesil
        r, g, b = v * 0.35, v, v * 0.10
    r5 = (r.astype(np.uint16) >> 3) & 0x1F
    g6 = (g.astype(np.uint16) >> 2) & 0x3F
    b5 = (b.astype(np.uint16) >> 3) & 0x1F
    return ((r5 << 11) | (g6 << 5) | b5).astype(">u2")


def square_crop(cam):
    """aktif alanin ortasindan kare kirpma; picamera2 surum farklarina dayanikli"""
    try:
        x, y, w, h = cam.capture_metadata()["ScalerCrop"]
    except Exception as e:
        print("kirpma okunamadi, varsayilan kullaniliyor:", e)
        return None
    side = min(w, h)
    return (x + (w - side) // 2, y + (h - side) // 2, side, side)


def main():
    lut = build_lut()
    lcd = GC9A01()
    lcd.fill(0x07E0)                   # 1 sn tam yesil: ekran kablolamasi dogru mu
    time.sleep(1)
    lcd.fill(0x0000)
    cam = None
    try:
        cam = Picamera2()
        cfg = cam.create_video_configuration(
            main={"size": (W, H), "format": "YUV420"},
            raw={"size": (2028, 1520)},    # tam gorus acili 2x2 binning modu
            transform=Transform(hflip=HFLIP, vflip=VFLIP),
            controls={"FrameRate": FPS},
        )
        cam.configure(cfg)
        cam.start()
        crop = square_crop(cam)        # 6 mm lensle ~43 derece dikey
        if crop:
            cam.set_controls({"ScalerCrop": crop})
            print("kirpma:", crop)

        n, t0 = 0, time.time()
        while True:
            yuv = cam.capture_array("main")
            y = yuv[:H, :W]            # sadece parlaklik duzlemi
            if ROTATE:
                y = np.rot90(y, ROTATE // 90)
            lcd.frame(lut[y].tobytes())
            n += 1
            if n % 60 == 0:
                print(f"{n / (time.time() - t0):.1f} FPS")
    except KeyboardInterrupt:
        pass
    finally:
        if cam is not None:
            cam.stop()
        lcd.close()


if __name__ == "__main__":
    main()
