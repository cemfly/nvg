#!/usr/bin/env python3
"""NVG v03: HQ kamera (IMX477) -> isleme hatti (YZ gurultu temizleyici dahil) -> GC9A01 LCD.

Calistirma (Pi'de, ~/nvg klasorunde):
  python3 nvg_v03.py                          # Ctrl+C ile cik; onizleme: http://<pi-ip>:8000
  python3 nvg_v03.py --set ai=0               # YZ kapali (klasik derin mod)
  python3 nvg_v03.py --set record_sec=5       # saha kaydi ~/nvg_kayit/
Tum ayarlar: nvg/config.py. Acilista otomatik baslatma ve cokunce yeniden baslatma:
tools/nvg_calistir.sh.
"""
import os
import sys

from nvg.app import main

if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    ncs2 = sys.modules.get("nvg.ncs2")
    if ncs2 is not None and ncs2.Ncs2Core.opened:
        os._exit(code)                  # temizlik main'de yapildi; libusb normal cikista cokuyor
    sys.exit(code)
