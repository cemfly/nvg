"""C dosyasini gerekirse derler ve yukler (Pi'de gcc). Derleyici yoksa cagiran numpy yoluna doner.
Baska derleyici: NVG_CC ortam degiskeni, ornegin PC'de "…/python.exe -m ziglang cc"."""
import ctypes
import os
import shlex
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

FLAGS = ("-O3", "-march=native", "-ffast-math", "-shared", "-fPIC")


def compiler():
    if os.environ.get("NVG_CC"):
        return shlex.split(os.environ["NVG_CC"])
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        raise RuntimeError("C derleyici yok")
    return [cc]


def load(name, flags=FLAGS, omp=False):
    """nvg/<name>.c -> ctypes kitapligi. Dosya adi kaynagin ozetini tasir: kaynak degisince yeniden derlenir
    (Pi'nin saati yanlis olsa da), acik olan eski kitaplik ezilmez. Olmazsa istisna.
    omp: satir dongulerini cekirdeklere bol (OpenMP); derleyicide yoksa tek cekirdekli derlenir"""
    if omp and sys.platform != "win32":
        os.environ.setdefault("GOMP_SPINCOUNT", "50000")               # is bitince ~0.2 ms bekle, uyu: ag da cekirdek ister
        try:
            return load(name, (*flags, "-fopenmp"))
        except Exception:
            pass
    src = Path(__file__).with_name(name + ".c")
    win = sys.platform == "win32"
    ext = ".dll" if win else ".so"
    lib = src.with_name(f"{name}-{zlib.crc32(src.read_bytes() + ' '.join(flags).encode()):08x}{ext}")
    if not lib.exists():
        tmp = src.with_name(f"{name}.{os.getpid()}{ext}")              # yarim kalan derleme kullanilmasin
        use = [f for f in flags if not (win and f == "-fPIC")]
        r = subprocess.run([*compiler(), *use, "-o", str(tmp), str(src), *([] if win else ["-lm"])],
                           capture_output=True, timeout=180, text=True, errors="replace")
        if r.returncode:
            raise RuntimeError(f"derlenemedi: {r.stderr.strip()[-300:]}")
        os.replace(tmp, lib)
        for old in [*src.parent.glob(f"{name}-*{ext}"), *src.parent.glob(f"{name}.{os.getpid()}.*")]:
            if old != lib:
                try:
                    old.unlink()
                except OSError:                                        # baska surec kullaniyor
                    pass
    return ctypes.CDLL(str(lib))
