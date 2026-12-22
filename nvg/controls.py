"""v4.1'in kumandasi: tac -> parlaklik, IR, kapatma; pil uyarisi. Ana dongu her turda step() cagirir.

Kural: hicbir aygit hatasi goruntuyu durdurmaz. Eksik ya da bozuk aygit gunluge yazilir, gerisi calisir.
Hepsi varsayilan kapali: --set crown=1 --set ir=1 --set battery=1
"""
import math
import time

LEVELS = tuple(round(0.7 ** k, 3) for k in range(11, -1, -1))    # %2 ... %100: her adim goze ayni buyuklukte gelir
SAY = 2.0                      # yazi ekranda (sn)
REMIND = 60.0                  # dusuk pil yazisi bu arayla
GRACE, LATER = 30.0, 180.0     # pil bitince geri sayim; basilinca erteleme


class Lamp:
    """IR aydinlatici (GPIO12 -> AO3400). ohm: LED'in seri direnci. 22 ohm surekli yanabilir. 10 ohm'da plastik
    yumusamasin diye en cok %60; %30 ustu 2 dk yanar, 2 dk dinlenir (3d/v41/docs/v41_MALZEME_VE_KABLO.md)"""
    BURN = 120.0

    def __init__(self, pin, level=1.0, ohm=22, clock=time.monotonic):
        if ohm < 10:
            raise ValueError(f"IR direnci {ohm} ohm: bu akim hesaplanmadi")
        self.level = level if ohm >= 22 else min(level, 0.6)
        self.limit = self.BURN if ohm < 22 and self.level > 0.3 else None
        self.clock, self.lit, self._t = clock, False, -math.inf
        from gpiozero import DigitalOutputDevice, PWMOutputDevice
        self.dev = DigitalOutputDevice(pin) if self.level >= 1 else PWMOutputDevice(pin, frequency=1000, initial_value=0)

    def set(self, on):
        """doner: yaniyor mu (dinlenme suresi dolmadan yanmaz)"""
        t = self.clock()
        if on and self.limit and not self.lit and t - self._t < self.limit:
            return False
        if on != self.lit:
            self.lit, self._t = on, t
            if self.level >= 1:
                self.dev.on() if on else self.dev.off()
            else:
                self.dev.value = self.level if on else 0
        return self.lit

    def expired(self):
        """sure dolduysa sondurur; bu turda sondurduyse True"""
        if self.lit and self.limit and self.clock() - self._t >= self.limit:
            self.set(False)
            return True
        return False

    def close(self):
        self.dev.off()
        self.dev.close()


class Controls:
    """crown: events(), left()   lamp: Lamp   battery: nvg.battery.Battery   (hepsi istege bagli)
    off: "tac" ya da "pil" olunca cagiran kapatmayi baslatir; olmazsa failed()"""

    def __init__(self, cfg, lcd, log=print, crown=None, lamp=None, battery=None, clock=time.monotonic):
        self.lcd, self.log, self.crown, self.lamp, self.battery, self.clock = lcd, log, crown, lamp, battery, clock
        self.i = min(range(len(LEVELS)), key=lambda i: abs(math.log(LEVELS[i] / cfg.brightness)))
        self.off, self._text, self._until = None, None, 0.0
        self._next = self._snooze = -math.inf          # siradaki pil hatirlatmasi; ertelemenin bitisi
        self._dead = None                              # pil yuzunden kapanma ani
        if crown is not None:
            lcd.set_brightness(LEVELS[self.i])

    @property
    def level(self):
        return LEVELS[self.i]

    def say(self, text, seconds=SAY):
        self._text, self._until = text, self.clock() + seconds

    def step(self):
        """olaylari isler. Doner: ekranin altina yazilacak yazi ya da None (her zamanki mod yazisi)"""
        t, turn = self.clock(), 0
        for name, n in self.crown.events() if self.crown is not None else ():
            if name == "turn":
                turn += n
            elif name == "press":
                self._press(t)
            elif name == "hold":
                self._ir()
            elif name == "off":
                self.off = "tac"
        if turn:
            self.i = min(max(self.i + turn, 0), len(LEVELS) - 1)
            self.lcd.set_brightness(self.level)
            self.say(f"ISIK {self.i + 1}")
        if self.lamp is not None and self.lamp.expired():
            self.say("IR DINLENIYOR")
        pil, left = self._battery(t), self.crown.left() if self.crown is not None else None
        if left is not None:
            return f"KAPANIYOR {math.ceil(left)}"
        return pil or (self._text if t < self._until else None)

    def _press(self, t):
        if self._dead is not None:
            self._dead, self._snooze = None, t + LATER
            self.say("ERTELENDI")
        else:
            self.say(self.status(), 3.0)

    def _ir(self):
        if self.lamp is None:
            self.say("IR YOK")
        elif self.lamp.lit:
            self.lamp.set(False)
            self.say("IR KAPALI")
        else:
            self.say("IR ACIK" if self.lamp.set(True) else "IR DINLENIYOR")

    def status(self):
        b = self.battery
        if b is None or b.percent is None or b.state is None:
            return "PIL OLCULMUYOR"
        return f"PIL %{b.percent:.0f}" + ("" if b.minutes is None else f" {b.minutes:.0f} DK")

    def _battery(self, t):
        b = self.battery
        if b is None:
            return None
        if b.state == "off" and t >= self._snooze:
            if self._dead is None:
                self._dead = t + GRACE
                self.log(f"pil bitti ({b.volts:.2f} V, %{b.percent:.0f}): {GRACE:.0f} sn sonra kapaniyor, taca basmak {LATER / 60:.0f} dk erteler")
            if t >= self._dead:
                self.off = "pil"
            return f"PIL BITTI {max(0, math.ceil(self._dead - t))}"
        self._dead = None
        if b.state in ("low", "off") and t >= self._next:
            self._next = t + REMIND
            self.say(self.status(), 3.0)
        return None

    def failed(self):
        """kapatma basarisiz: goruntu surer. Pil yuzundense yeniden dene ama her karede degil"""
        if self.off == "pil":
            self._dead, self._snooze = None, self.clock() + LATER
        self.off = None
        self.say("KAPANMADI", 4.0)

    def close(self):
        for d in (self.lamp, self.crown, self.battery):
            try:
                if d is not None:
                    d.close()
            except Exception as e:
                self.log(f"kumanda kapatilirken: {e!r}")


def build(cfg, lcd, log=print):
    """ayarlardaki aygitlarla Controls; hicbiri istenmemisse None"""
    if not (cfg.crown or cfg.ir or cfg.battery):
        return None

    def tried(name, on, make):
        if not on:
            return None
        try:
            return make()
        except Exception as e:
            log(f"{name} yok: {e!r}")
            return None

    def crown():
        from nvg.crown import Crown
        return Crown(cfg)

    def battery():
        from nvg.battery import Battery, Max17048
        return Battery(Max17048(cfg.i2c_bus).read, cfg.battery_low, cfg.battery_off, cfg.battery_off_v, log=log).start()

    c = Controls(cfg, lcd, log, tried("tac", cfg.crown, crown), tried("IR", cfg.ir, lambda: Lamp(cfg.pin_ir, cfg.ir_level, cfg.ir_ohm)),
                 tried("pil karti", cfg.battery, battery))
    from nvg import power
    log("kumanda: " + ", ".join(n for n, d in (("tac", c.crown), ("IR", c.lamp), ("pil", c.battery)) if d is not None)
        + (" | kapatma izni var" if power.ready() else " | KAPATMA IZNI YOK, nvg/power.py'deki satiri ekle"))
    return c
