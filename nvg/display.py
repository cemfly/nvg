"""Waveshare 1.28" GC9A01 (240x240, RGB565, SPI) surucusu ve ayri yazma is parcacigi.

Baglanti (40 pinli header, fiziksel pin): VCC 1, GND 6, DIN 19 (GPIO10), CLK 23 (GPIO11),
CS 24 (GPIO8), DC 22 (GPIO25), RST 13 (GPIO27), BL 12 (GPIO18).
"""
import threading
import time

import numpy as np

W = H = 240
SOFT_MIN = 0.10                # yazilim PWM'i bunun altinda titrer: gerisini renk tablosu karartir


def dim_table(ratio):
    """isigi ratio katina dusuren 65536'lik RGB565 tablosu (panelin gamasi ~2.2 sayilir)"""
    v, f = np.arange(65536), ratio ** (1 / 2.2)
    part = lambda shift, top: np.rint((v >> shift & top) * f).astype(int) << shift        # noqa: E731
    return (part(11, 31) | part(5, 63) | part(0, 31)).astype(">u2")


class GC9A01:
    dim = None                     # dim_table(): yalniz yazilim PWM'inin inemedigi parlakliklarda

    def __init__(self, spi_hz=40_000_000, pin_dc=25, pin_rst=27, pin_bl=18, brightness=1.0, bus=0, dev=0, dimmable=False, hard_pwm=False):
        """bus, dev: SPI hatti ve secim ucu. dimmable: parlaklik calisirken degisecek. hard_pwm: nvg/pwm.py"""
        import spidev
        from gpiozero import DigitalOutputDevice, PWMOutputDevice
        self.dc = self.rst = self.bl = self.spi = None
        try:
            self.dc = DigitalOutputDevice(pin_dc)
            self.rst = DigitalOutputDevice(pin_rst, initial_value=True)
            if hard_pwm:
                from nvg.pwm import HardPwm
                try:
                    self.bl = HardPwm(pin_bl)
                except Exception as e:
                    print(f"donanim PWM'i acilmadi, yazilim PWM'i: {e}", flush=True)
            if self.bl is None:                  # 1'den kucuk parlaklik: lgpio yazilim PWM'i (deneysel, titreme yapabilir)
                self.bl = (PWMOutputDevice(pin_bl, frequency=1000, initial_value=0) if brightness < 1.0 or dimmable
                           else DigitalOutputDevice(pin_bl))
            self.spi = spidev.SpiDev()
            self.spi.open(bus, dev)              # sag goz: SPI0 CE0 (pin 24)
            self.spi.max_speed_hz = int(spi_hz)
            self.spi.mode = 0
            self._reset()
            self._init()
            self._window()
            self.fill(0x0000)                    # isik acilmadan once: GRAM'daki eski/rastgele kare gorunmesin
            self.set_brightness(brightness)
        except Exception:
            self.close()                         # pinler mesgul kalmasin
            raise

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
        c(0x3A, 0x05)                            # RGB565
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
        c(0x35)                                  # tearing effect on
        c(0x21)                                  # inversion on (IPS panel)
        c(0x11)                                  # sleep out
        time.sleep(0.12)
        c(0x29)                                  # display on
        time.sleep(0.02)

    def _window(self):
        """tum ekran; bir kez yeter: her RAMWR (0x2C) yazma imlecini pencere basina alir"""
        self.cmd(0x2A, 0x00, 0x00, 0x00, W - 1)
        self.cmd(0x2B, 0x00, 0x00, 0x00, H - 1)

    def frame(self, buf):
        """buf: (240,240) ya da 57600 elemanli '>u2' numpy dizisi (bitisik) ya da bytes"""
        if self.dim is not None and isinstance(buf, np.ndarray):
            buf = self.dim[buf]
        self.cmd(0x2C)
        self.dc.on()
        # rotate=90/270 sonrasi dizi Fortran sirali olur; spidev sadece C sirali tampon kabul eder
        self.spi.writebytes2(np.ascontiguousarray(buf) if isinstance(buf, np.ndarray) else buf)

    def fill(self, color565):
        self.frame(np.full(W * H, color565, dtype=">u2"))

    def set_brightness(self, level):
        level, kind = max(0.0, min(1.0, level)), type(self.bl).__name__
        if kind in ("PWMOutputDevice", "HardPwm"):
            duty = level if kind == "HardPwm" or level == 0 else max(level, SOFT_MIN)
            self.dim = None if duty == level else dim_table(level / duty)
            self.bl.value = duty
        elif level > 0:
            self.bl.on()
        else:
            self.bl.off()

    def close(self):
        for fn in (lambda: self.bl.off(), lambda: self.spi.close()):
            try:
                fn()
            except Exception:
                pass
        for dev in (self.dc, self.rst, self.bl):
            try:
                if dev is not None:
                    dev.close()
            except Exception:
                pass


def no_camera_frame():
    """kamera yokken: siyah ekran ortasinda sonuk kirmizi kare (donmus goruntu yerine)"""
    f = np.zeros((H, W), dtype=">u2")
    f[110:130, 110:130] = 0x3800
    return f


class DisplayWriter(threading.Thread):
    """ekrana yazmayi ana donguden ayirir: SPI yazilirken bir sonraki kare islenir.
    Tek yuvali: yazici mesgulken gelen yeni kare eskisinin yerini alir (gecikme birikmez)."""

    def __init__(self, lcd):
        super().__init__(daemon=True, name="ekran")
        self.lcd = lcd
        self.error = None
        self.frames = self.replaced = 0          # yazilan; yazilamadan yerine yenisi gelen
        self.on_shown = None                     # olcumde: f(kare no, yazma basi, sonu)
        self._buf = self._tag = None
        self._stopping = False
        self._cv = threading.Condition()

    def submit(self, buf, tag=None):
        with self._cv:
            self.replaced += self._buf is not None
            self._buf, self._tag = buf, tag
            self._cv.notify()

    def run(self):
        while True:
            with self._cv:
                while self._buf is None and not self._stopping:
                    self._cv.wait(0.5)
                if self._stopping:
                    return
                buf, tag, self._buf = self._buf, self._tag, None
            try:
                t = time.monotonic()
                self.lcd.frame(buf)
                self.frames += 1
                if self.on_shown is not None and tag is not None:
                    self.on_shown(tag, t, time.monotonic())
            except Exception as e:               # ana dongu bunu gorur ve programi yeniden baslatir
                self.error = e
                return

    def stop(self, timeout=1.0):
        with self._cv:
            self._stopping = True
            self._cv.notify()
        self.join(timeout)
