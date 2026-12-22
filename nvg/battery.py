"""Pil duzeyi: MAX17048 olcum karti (I2C 0x36, pin 3 ve 5), hucreye dogrudan bagli.

Neden ayri kart: Pi pili goremez. Boost cikisi pil bitene kadar 5.1 V'ta kalir, sonra koruma karti keser ve goruntu
habersiz kararir. Kart v4.1'in malzeme listesinde yok, eklenmesi onerildi (docs/V41_YAZILIM.md).
Okuma ayri is parcacigindadir: takilan bir I2C hatti goruntuyu bekletmez.
"""
import ctypes
import statistics
import threading
import time
from collections import deque

I2C_RDWR, I2C_M_RD = 0x0707, 0x0001
EVERY = 5.0                    # sn
SPAN, MIN_SPAN, MIN_DROP = 900.0, 300.0, 1.5     # kalan sure: son 15 dk'nin egimi; en az 5 dk ve %1.5 dusus gerekir


class _Msg(ctypes.Structure):
    _fields_ = [("addr", ctypes.c_uint16), ("flags", ctypes.c_uint16), ("len", ctypes.c_uint16), ("buf", ctypes.POINTER(ctypes.c_uint8))]


class _Rdwr(ctypes.Structure):
    _fields_ = [("msgs", ctypes.POINTER(_Msg)), ("n", ctypes.c_uint32)]


class Max17048:
    def __init__(self, bus=1, addr=0x36):
        self.f, self.addr = open(f"/dev/i2c-{bus}", "r+b", buffering=0), addr

    def word(self, reg):
        """tekrarli baslangicla 16 bit okuma"""
        import fcntl
        a, d = (ctypes.c_uint8 * 1)(reg), (ctypes.c_uint8 * 2)()
        m = (_Msg * 2)(_Msg(self.addr, 0, 1, a), _Msg(self.addr, I2C_M_RD, 2, d))
        fcntl.ioctl(self.f, I2C_RDWR, _Rdwr(m, 2))
        return d[0] << 8 | d[1]

    def read(self):
        """(volt, yuzde)"""
        return convert(self.word(0x02), self.word(0x04))


def convert(vcell, soc):
    """MAX17048 kayitlari: VCELL 78.125 uV, SOC 1/256 %"""
    return vcell * 78.125e-6, min(100.0, soc / 256)


class Battery:
    """read: () -> (volt, yuzde). state: "ok", "low", "off" ya da None (okunamiyor)"""

    def __init__(self, read, low=20.0, off=7.0, off_v=3.3, clock=time.monotonic, log=print):
        self.read, self.low, self.off, self.off_v, self.clock, self.log = read, low, off, off_v, clock, log
        self.state = self.percent = self.volts = self.minutes = None
        self._last, self._hist, self._bad, self._under = deque(maxlen=5), deque(), 0, 0
        self._stop = threading.Event()

    def start(self):
        threading.Thread(target=self._run, daemon=True, name="pil").start()
        return self

    def _run(self):
        while True:
            self.poll()
            if self._stop.wait(EVERY):
                return

    def close(self):
        self._stop.set()

    def poll(self):
        try:
            v, p = self.read()
            if not (2.0 < v < 4.6 and 0 <= p <= 100):          # 1S disi deger: okuma bozuk ya da hucre bagli degil
                raise ValueError(f"akla yakin degil: {v:.2f} V, %{p:.0f}")
        except Exception as e:
            self._bad += 1
            if self._bad == 3:
                self.state = None
                self.log(f"pil okunamiyor: {e}")
            return
        self._bad = 0
        self._feed(v, p, self.clock())

    def _feed(self, v, p, t):
        self._last.append((v, p))
        self.volts, self.percent = (statistics.median(x[i] for x in self._last) for i in (0, 1))
        self._hist.append((t, self.percent))
        while t - self._hist[0][0] > SPAN:
            self._hist.popleft()
        (t0, p0), self.minutes = self._hist[0], None
        if t - t0 >= MIN_SPAN and p0 - self.percent >= MIN_DROP:
            self.minutes = max(0.0, (self.percent - self.off) * (t - t0) / (p0 - self.percent) / 60)
        self._under = self._under + 1 if v <= self.off_v or p <= self.off else 0        # yuk vurunca voltaj bir an coker: ust uste 3
        if self._under >= 3:
            self.state = "off"
        elif self.state != "off" or self._under == 0:
            edge = self.low + (3 if self.state == "low" else 0)                          # sinirda yanip sonmesin
            self.state = "low" if self.percent <= edge else "ok"
