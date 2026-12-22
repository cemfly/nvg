"""Sensorun 12 bit ham Bayer karesi -> 240x240 parlaklik.

Ortadaki 1440x1440 alan 6x6 toplanir (36 piksel, butun renkler), sonra ton tablosuyla ISP'nin Y
olcegine benzer bir olcege cevrilir: siyah 16, doyma 235, karanlikta dogrusal (~0.31 Y / DN).
Boylece Processor'in esikleri anlamini korur, ama deger 8 bite yuvarlanmaz ve siyahin altina
dusen gurultu kirpilmaz. 14 Ara 2026 olcumu: ince ayrintida sinyal/gurultu gucu ISP'nin 3.5-6 kati.
"""
import ctypes
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

SIZE = (2028, 1520)            # ham kare (genislik, yukseklik); tam gorus acili 2x2 binning
BIN, N = 6, 240
TOP, LEFT = (SIZE[1] - BIN * N) // 2, (SIZE[0] - BIN * N) // 2
BLACK, WHITE, KNEE = 256.0, 4095.0, 250.0
DARK = 256.8                   # 22x kazancta olculen gercek karanlik duzeyi (14 Ara 2026); kisa pozlama telafisinin sifiri
# 12 bit DN; KNEE: ton egrisinin dogrusaldan ayrildigi yer

_x = np.arange(int(WHITE) * BIN * BIN + 1, dtype=np.float64) / (BIN * BIN) - BLACK
_LUT = (16 + 219 * np.log1p(np.maximum(_x, -0.9 * KNEE) / KNEE)
        / np.log1p((WHITE - BLACK) / KNEE)).astype(np.float32)
del _x

_native = None


def as_bayer(buf):
    """picamera2'nin uint8 tamponu -> uint16 kare; beklenen (paketsiz) duzende degilse ValueError"""
    if buf.dtype == np.uint8 and buf.ndim == 2 and buf.shape[1] % 2 == 0:
        buf = buf.view(np.uint16)
    if buf.dtype != np.uint16 or buf.ndim != 2 or buf.shape[0] != SIZE[1] or buf.shape[1] < SIZE[0]:
        raise ValueError(f"beklenmeyen ham kare: {buf.dtype} {buf.shape}")
    return buf


def bin6_numpy(raw):
    a = raw[TOP:TOP + BIN * N, LEFT:LEFT + BIN * N]
    return a.reshape(N, BIN, BIN * N).sum(axis=1, dtype=np.uint32).reshape(N, N, BIN).sum(axis=2, dtype=np.uint32)


def load_native(log=print):
    """bin6.c'yi gerekirse derleyip yukler; olmazsa numpy yolu kalir (yavas, ayni sonuc)"""
    global _native
    src = Path(__file__).with_name("bin6.c")
    lib = src.with_suffix(".so")
    try:
        if not lib.exists() or lib.stat().st_mtime < src.stat().st_mtime:
            cc = shutil.which("gcc") or shutil.which("cc")
            if cc is None:
                raise RuntimeError("C derleyici yok")
            tmp = lib.with_suffix(f".{os.getpid()}.tmp")       # yarim kalan derleme kullanilmasin
            subprocess.run([cc, "-O3", "-march=native", "-shared", "-fPIC", "-o", str(tmp), str(src)],
                           check=True, capture_output=True, timeout=60)
            os.replace(tmp, lib)
        fn = ctypes.CDLL(str(lib)).bin6
        fn.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p, ctypes.c_int]
        fn.restype = None
        _native = fn
    except Exception as e:
        _native = None
        log(f"ham toplama numpy ile calisacak (C yuklenemedi: {e})")
    return _native is not None


def bin6(raw):
    if _native is None:
        return bin6_numpy(raw)
    a = raw[TOP:TOP + BIN * N, LEFT:LEFT + BIN * N]
    out = np.empty((N, N), np.uint32)
    _native(a.ctypes.data, a.strides[0] // 2, out.ctypes.data, N)
    return out


P_TOP, P_SHAPE = TOP % BIN, (252, 338)      # kayit: butun genislik; ortadaki 240x240 canli goruntuyle ayni alan


def planes(raw):
    """4 Bayer konumu ayri ayri, 6x6 blokta 9'ar piksel toplami: kayipsiz uint16 (4, 252, 338).
    Egitim kaydi icin; canli goruntu bin6 kullanir."""
    h, w = P_SHAPE
    a = raw[P_TOP:P_TOP + BIN * h, :BIN * w]
    out = np.empty((4, h, w), np.uint16)
    for i in range(4):
        q = a[i // 2::2, i % 2::2]
        rows = q[0::3] + q[1::3] + q[2::3]                # 3 * 4095 uint16'ya sigar
        out[i] = rows[:, 0::3] + rows[:, 1::3] + rows[:, 2::3]
    return out


def planes_to_sums(p):
    """(..., 4, 252, 338) -> canli goruntunun 240x240 toplami"""
    y, x = (TOP - P_TOP) // BIN, LEFT // BIN
    return p[..., y:y + N, x:x + N].sum(axis=-3, dtype=np.uint32)


def to_y(sums, scale=1.0):
    """scale: isareti (siyahin ustunu) bu katla carpar; kisa pozlamada parlaklik sabit kalsin diye"""
    if scale != 1.0:
        b = DARK * BIN * BIN
        sums = np.maximum((sums.astype(np.float32) - b) * scale + b, 0).astype(np.int64)
    return _LUT.take(sums, mode="clip")


_TONE = float(219 / np.log1p((WHITE - BLACK) / KNEE))     # np.float64 sabiti numpy 2'de kareyi 64 bite cevirir


def tone(s):
    """isaret (DN, gercek karanligin ustu) -> Y esdegeri; to_y ile ayni egri, tabloya yuvarlanmadan"""
    return 16 + _TONE * np.log1p(np.maximum(s + DARK - BLACK, -0.9 * KNEE) / KNEE)


def from_tone(y):
    """tone'un tersi: to_y ciktisindan dogrusal isaret (DN)"""
    return KNEE * np.expm1((y - 16) / _TONE) + BLACK - DARK


def load_dark(path, hflip=False, vflip=False, log=print):
    """sabit desen haritasi (240x240 DN, DARK cikarilmis); yoksa ya da bozuksa None"""
    if not path.exists():
        return None
    try:
        with np.load(path) as z:
            d = z["dn"].astype(np.float32)
        if d.shape != (N, N) or not np.isfinite(d).all():
            raise ValueError(f"bicim {d.shape}")
    except Exception as e:
        log(f"karanlik haritasi okunamadi, kullanilmiyor: {e}")
        return None
    return np.ascontiguousarray(d[::-1 if vflip else 1, ::-1 if hflip else 1])


def linear_dn(sums):
    """6x6 toplam -> siyahin ustundeki DN (float32); gurultu siyahin altina da duser, kirpilmaz"""
    return np.float32(sums) * np.float32(1 / BIN ** 2) - np.float32(DARK)


def from_request(req, scale=1.0, linear=False):
    """picamera2 istegi -> 240x240 float32: Y esdegeri ya da (linear) ham DN; tampon kopyalanmadan okunur"""
    try:
        from picamera2 import MappedArray
    except ImportError:                        # PC testleri
        sums = bin6(as_bayer(req.make_array("raw")))
    else:
        with MappedArray(req, "raw", write=False) as m:
            sums = bin6(as_bayer(m.array))
    return linear_dn(sums) if linear else to_y(sums, scale)
