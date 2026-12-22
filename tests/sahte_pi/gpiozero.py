"""Pinsiz gpiozero. SAHTE_TAC: programa tac hareketi oynatir, "2:sag 2.5:sag 3:bas:5.4" = 2. sn'de bir kademe, 3. sn'de
5.4 sn basili (sureler program acildiktan sonra). SAHTE_IZ: cikis pinlerinin degisimleri bu dosyaya yazilir"""
import os
import threading
import time


def _note(pin, v):
    if os.environ.get("SAHTE_IZ"):
        with open(os.environ["SAHTE_IZ"], "a") as f:
            f.write(f"{pin} {v:.3f}\n")


class DigitalInputDevice:
    pins = {}

    def __init__(self, pin, pull_up=None, **k):
        self.pin, self.value, self.when_activated, self.when_deactivated = pin, 0, None, None
        DigitalInputDevice.pins[pin] = self
        if len(DigitalInputDevice.pins) == 3 and os.environ.get("SAHTE_TAC"):
            threading.Thread(target=self._play, args=(os.environ["SAHTE_TAC"], list(DigitalInputDevice.pins.values())), daemon=True).start()

    def drive(self, v):
        self.value = v
        f = self.when_activated if v else self.when_deactivated
        if f:
            f()

    @staticmethod
    def _play(script, pins):
        t0, (a, b, p) = time.monotonic(), pins
        for step in script.split():
            at, what, *arg = step.split(":")
            time.sleep(max(0.0, t0 + float(at) - time.monotonic()))
            if what == "bas":
                p.drive(1)
                time.sleep(float(arg[0]))
                p.drive(0)
            else:
                x, y = (a, b) if what == "sag" else (b, a)
                for d, v in ((x, 1), (y, 1), (x, 0), (y, 0)):
                    d.drive(v)

    def close(self):
        pass


class DigitalOutputDevice:
    def __init__(self, pin, active_high=True, initial_value=False, **k):
        self.pin, self.value = pin, initial_value

    def on(self):
        self.value = 1
        _note(self.pin, 1)

    def off(self):
        self.value = 0
        _note(self.pin, 0)

    def close(self):
        pass


class PWMOutputDevice(DigitalOutputDevice):
    def __init__(self, pin, frequency=100, initial_value=0, **k):
        self.pin, self._v = pin, initial_value

    @property
    def value(self):
        return self._v

    @value.setter
    def value(self, v):
        self._v = v
        _note(self.pin, v)
