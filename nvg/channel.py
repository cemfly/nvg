"""Iki goz: ayni program iki kez calisir, her surec bir kamera ve bir ekran (--set channel=sag / sol).

Neden iki surec: bugunku kod oldugu gibi kullanilir, bir goz cokerse obur goz kalir, iki kameranin beklemesi birbirine
karismaz. Tac, pil ve IR yalniz sagdadir; sol parlakligi ve kapanmayi Shared'dan okur. Iki surecin Pi 5'e sigip
sigmadigi olculmedi.
"""
import json
import os
import time
from pathlib import Path

# pinler GPIO numarasi; tablo 3d/v41/docs/v41_MALZEME_VE_KABLO.md. Acikca verilen ayar bunlari ezer
PRESETS = {"sag": {}, "sol": {"camera_num": 1, "spi_bus": 1, "pin_dc": 23, "pin_rst": 24, "pin_bl": 13, "preview_port": 8001,
                              "crown": 0, "ir": 0, "battery": 0}}


class Shared:
    """her goz kendi dosyasini yazar, obururununkini okur. /dev/shm bellektedir (SD'ye yazmaz); os.replace yarim okumayi onler"""

    def __init__(self, side, base="/dev/shm", clock=time.monotonic):
        other = {"sag": "sol", "sol": "sag"}[side]
        self.mine, self.other, self.clock = Path(base) / f"nvg_{side}.json", Path(base) / f"nvg_{other}.json", clock

    def put(self, **state):
        tmp = self.mine.with_suffix(".yeni")
        tmp.write_text(json.dumps({"t": self.clock(), **state}))
        os.replace(tmp, self.mine)

    def peer(self, max_age=1.0):
        """oburunun son durumu; yoksa ya da eskiyse None"""
        try:
            d = json.loads(self.other.read_text())
            return d if 0 <= self.clock() - d["t"] <= max_age else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def close(self):
        self.mine.unlink(missing_ok=True)


class Follower:
    """sol gozun kumandasi: Controls ile ayni arayuz, sagin parlakligini izler. Sag gorunmuyorsa son deger kalir"""

    def __init__(self, shared, lcd, cfg):
        self.shared, self.lcd, self.level, self.off = shared, lcd, cfg.brightness, None

    def step(self):
        d = self.shared.peer()
        if d and d.get("level") not in (None, self.level):
            self.level = d["level"]
            self.lcd.set_brightness(self.level)
        return d.get("say") if d else None

    def close(self):
        pass
