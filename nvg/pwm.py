"""Donanim PWM'i (cekirdegin sysfs arayuzu): yazilim PWM'inin aksine titremez, %2'ye kadar iner.

config.txt'e bir satir ister, yoksa pin PWM'e bagli degildir ve ekran karanlik kalir; o yuzden ayrica acilir (bl_hard=1):
  dtoverlay=pwm-2chan,pin=18,func=2,pin2=13,func2=4
"""
import time
from pathlib import Path

CHIPS = {"fe20c000": {12: 0, 18: 0, 13: 1, 19: 1},              # Pi 4: 12 ile 18 ayni kanal
         "1f00098000": {12: 0, 13: 1, 18: 2, 19: 3}}            # Pi 5 (RP1)


class HardPwm:
    def __init__(self, pin, hz=5000, root="/sys/class/pwm", patience=1.0):
        found = [(c, CHIPS[a][pin]) for c in sorted(Path(root).glob("pwmchip*")) for a in CHIPS if a in str(c.resolve()) and pin in CHIPS[a]]
        if not found:
            raise OSError(f"GPIO{pin} icin donanim PWM'i yok (config.txt: dtoverlay=pwm-2chan)")
        chip, ch = found[0]
        self.dir, self.period = chip / f"pwm{ch}", round(1e9 / hz)
        if not self.dir.exists():
            (chip / "export").write_text(str(ch))
        end = time.monotonic() + patience
        while True:                                             # yazma iznini udev biraz sonra verir
            try:
                self._write("duty_cycle", 0)
                break
            except OSError:
                if time.monotonic() > end:
                    raise
                time.sleep(0.02)
        self._write("period", self.period)
        self._write("enable", 1)
        self._value = 0.0

    def _write(self, name, v):
        (self.dir / name).write_text(str(v))

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, v):
        self._value = max(0.0, min(1.0, v))
        self._write("duty_cycle", round(self._value * self.period))

    def off(self):
        self.value = 0.0

    def close(self):
        self._write("enable", 0)
