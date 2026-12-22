"""C dosyasini gerekirse derler ve yukler (Pi'de gcc). Derleyici yoksa cagiran numpy yoluna doner.
Baska derleyici: NVG_CC ortam degiskeni, ornegin PC'de "…/python.exe -m ziglang cc"."""
import ctypes
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

FLAGS = ("-O3", "-march=native", "-ffast-math", "-shared", "-fPIC")


def compiler():
    if os.environ.get("NVG_CC"):
        return shlex.split(os.environ["NVG_CC"])
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        raise RuntimeError("C derleyici yok")
    return [cc]


def load(name, flags=FLAGS):
    """nvg/<name>.c -> ctypes kitapligi; kaynak yeniyse yeniden derlenir. Olmazsa istisna"""
    src = Path(__file__).with_name(name + ".c")
    lib = src.with_suffix(".dll" if sys.platform == "win32" else ".so")
    if not lib.exists() or lib.stat().st_mtime < src.stat().st_mtime:
        tmp = lib.with_name(f"{name}.{os.getpid()}{lib.suffix}")       # yarim kalan derleme kullanilmasin
        win = [f for f in flags if f != "-fPIC"] if sys.platform == "win32" else flags
        libs = [] if sys.platform == "win32" else ["-lm"]
        r = subprocess.run([*compiler(), *win, "-o", str(tmp), str(src), *libs], capture_output=True, timeout=180, text=True, errors="replace")
        if r.returncode:
            raise RuntimeError(f"derlenemedi: {r.stderr.strip()[-300:]}")
        os.replace(tmp, lib)
        for extra in lib.parent.glob(f"{name}.{os.getpid()}.*"):       # Windows derleyicisinin yan dosyalari
            extra.unlink()
    return ctypes.CDLL(str(lib))
