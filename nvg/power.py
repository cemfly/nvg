"""Guvenli kapatma. Surgu gucu keser: isletim sistemi kapanmadan kesilirse SD kart bozulabilir.

Pi'de bir kez (sudo sifresiyle, geri alinabilir):  sudo visudo -f /etc/sudoers.d/nvg-kapat
  rdm ALL=(root) NOPASSWD: /usr/sbin/poweroff
"""
import os
import subprocess
from pathlib import Path

CMD = "/usr/sbin/poweroff"


def ready(run=subprocess.run):
    """sifresiz kapatma izni var mi"""
    try:
        return run(["sudo", "-n", "-l", CMD], capture_output=True, timeout=5).returncode == 0
    except Exception:
        return False


def off(log=print, run=subprocess.run, stop_file=None):
    """isletim sistemini kapatir; olmadiysa False (program surer). stop_file: sarmalayici yeniden baslatmasin"""
    stop_file = stop_file or Path.home() / "nvg_dur"
    try:
        stop_file.touch()
        os.sync()
        r = run(["sudo", "-n", CMD], capture_output=True, text=True, timeout=15)
        if r.returncode == 0:
            log("isletim sistemi kapaniyor")
            return True
        why = (r.stderr or "").strip() or f"cikis kodu {r.returncode}"
    except Exception as e:
        why = repr(e)
    log(f"KAPATILAMADI: {why}. Izin satiri: nvg/power.py")
    stop_file.unlink(missing_ok=True)
    return False
