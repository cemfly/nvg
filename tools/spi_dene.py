#!/usr/bin/env python3
"""Ekran kablosunun (SPI) denemesi. Goruntu programi kapali olmali: tools/pi_06.sh spi | halka bunu kendisi yapar.

  python3 tools/spi_dene.py [sn]          her hizda sn (10) saniye desen. Ekrana bak: karincalanma, ziplayan satir,
                                          bozuk renk hangi hizda basliyor? Bozulmayan en yuksek hizin bir alti secilir
  python3 tools/spi_dene.py halka [sn]    olcum: kablonun ekran ucunda DIN telini (pin 19) ikinci bir tele degdir, o teli
                                          MISO'ya (pin 21) tak. Giden bitlerle donenler karsilastirilir

halka testi gidis-donus yolunu olcer (ekranin gordugunun iki kati): gecerse o hiz ekran icin de saglamdir, yuksek hizda
kalirsa ekranin da bozulacagi kesin degildir; son sozu desen soyler. Ekran bagli kalabilir, halkada resette tutulur.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nvg.config import Config  # noqa: E402
from nvg.overlay import render  # noqa: E402

HZ = (20_000_000, 25_000_000, 31_250_000, 40_000_000, 50_000_000, 62_500_000)
FRAME_BITS, BLOCK = 240 * 240 * 16, 4096


def pattern(hz, i):
    """(240, 240) >u2: dort bolgede en zor desenler, ortada hiz yazisi, altta yuruyen cubuk. Cubuk disinda hic degismez:
    kipirdayan her sey hatadir"""
    y, x = np.mgrid[:240, :240]
    f = np.where((x + y) & 1, 0xFFFF, 0).astype(np.uint16)                                    # tek piksel dama
    f[:120, 120:] = np.where(x & 1, 0xAAAA, 0x5555)[:120, 120:]                               # her bit degisir
    f[120:, :120] = (((x // 4) << 11) | ((y // 4) << 5) | (x // 4))[120:, :120] & 0xFFFF      # renk gecisi
    f[120:, 120:] = np.where(y & 1, 0x07E0, 0xF81F)[120:, 120:]
    m = render(f"{hz / 1e6:.0f}", 6)
    top, left = 120 - m.shape[0] // 2, 120 - m.shape[1] // 2
    f[top - 6:top + m.shape[0] + 6, left - 6:left + m.shape[1] + 6] = 0
    f[top:top + m.shape[0], left:left + m.shape[1]][m] = 0xFFFF
    f[205:213, 60:180] = 0
    f[205:213, 60 + 2 * i % 112:68 + 2 * i % 112] = 0x07E0
    return f.astype(">u2")


def bit_errors(sent, got):
    """yanlis bit sayisi"""
    a, b = np.frombuffer(bytes(sent), np.uint8), np.frombuffer(bytes(got), np.uint8)
    n = min(len(a), len(b))
    return int(np.unpackbits(a[:n] ^ b[:n]).sum()) + 8 * (len(a) - n)


def loop(spi, hz, seconds, clock=time.monotonic, rng=None):
    """MOSI -> MISO. Doner: (gonderilen bit, yanlis bit)"""
    rng, spi.max_speed_hz, bits, bad, t = rng or np.random.default_rng(0), int(hz), 0, 0, clock()
    blocks = [rng.integers(0, 256, BLOCK, np.uint8).tobytes() for _ in range(6)] + [bytes([0xAA, 0x55] * (BLOCK // 2)), bytes([0xFF, 0x00] * (BLOCK // 2))]
    while clock() - t < seconds:
        for b in blocks:
            bad += bit_errors(b, spi.xfer2(list(b)))
            bits += 8 * len(b)
    return bits, bad


def verdict(bits, bad):
    if bad > bits // 5:
        return "BAGLANTI YOK: pin 19 ile 21 kablonun ucunda birlesmis mi?"
    if bad:
        per = bad / bits * FRAME_BITS
        return f"BOZUK: {bad} yanlis bit, kare basina ~{per:.2g}"
    return f"temiz ({bits / 1e6:.0f} Mbit'te 0 hata; %95 guvenle her {bits / 3 / FRAME_BITS:.0f} karede 1 bitten az)"


def show(lcd, hz, seconds, clock=time.monotonic):
    """desen; doner: kare basina ms (ortanca)"""
    lcd.spi.max_speed_hz, t0, took, i = int(hz), clock(), [], 0
    while clock() - t0 < seconds:
        f, t = pattern(hz, i), clock()
        lcd.frame(f)
        took.append(clock() - t)
        i += 1
    return float(np.median(took)) * 1000


def main(args):
    seconds, cfg = float(next((a for a in args if a.replace(".", "").isdigit()), 10)), Config()
    if "halka" in args:
        import spidev
        from gpiozero import DigitalOutputDevice
        rst = DigitalOutputDevice(cfg.pin_rst, initial_value=False)                           # ekran veriyi komut sanmasin
        spi = spidev.SpiDev()
        spi.open(0, 0)
        spi.mode = 0
        try:
            for hz in HZ:
                print(f"{hz / 1e6:5.1f} MHz  {verdict(*loop(spi, hz, seconds))}", flush=True)
        finally:
            spi.close()
            rst.close()
        return 0
    from nvg.display import GC9A01
    lcd = GC9A01(HZ[0], cfg.pin_dc, cfg.pin_rst, cfg.pin_bl, 1.0)
    try:
        for hz in HZ:
            ms = show(lcd, hz, seconds)
            print(f"{hz / 1e6:5.1f} MHz istendi: kare {ms:5.1f} ms, gercek ~{FRAME_BITS / ms / 1000:.1f} MHz, ekrana en cok {1000 / ms:.0f} FPS", flush=True)
    finally:
        lcd.close()
    print("Hangi hizda karincalanma, ziplama ya da renk bozulmasi basladi? Bir alt hizi kullan: --set spi_hz=<hiz>")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
