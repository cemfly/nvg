"""v4.1'in doner taci (EC11 kodlayici). Turn ve Press saf mantiktir, donanimsiz sinanir; Crown onlari gpiozero'ya baglar.

cevir: "turn" (+1/-1)   kisa bas: "press"   HOLD sn basili tutup birak: "hold"   OFF sn basili tut: "off"
WARN'dan sonra ekranda geri sayim gorunur; o sirada birakmak kapatmadan vazgecmektir.
"""
import time
from collections import deque
from functools import partial

HOLD, WARN, OFF, BOUNCE = 1.0, 2.5, 5.0, 0.03          # sn
STEP = {(0, 2): 1, (2, 3): 1, (3, 1): 1, (1, 0): 1, (2, 0): -1, (3, 2): -1, (1, 3): -1, (0, 1): -1}     # once A kapanir: saga


class Turn:
    """iki telin kenarlarindan kademe. edges: bir kademede kac kenar (20 kademe / 20 darbe: 4, 30 kademe / 15 darbe: 2).
    Kademe yalniz dinlenme konumunda sayilir: kontak sicramasi da kacan kenar da birikmez"""

    def __init__(self, edges=4, start=(0, 0)):
        if edges not in (2, 4):
            raise ValueError(f"crown_edges 2 ya da 4 olmali: {edges}")
        self.edges, self.rest, self.s, self.n = edges, (0,) if edges == 4 else (0, 3), start[0] << 1 | start[1], 0

    def feed(self, a, b):
        """a, b: 1 = kontak kapali. Doner: -1, 0, +1"""
        s = a << 1 | b
        self.n, self.s = self.n + STEP.get((self.s, s), 0), s
        if s not in self.rest:
            return 0
        n, self.n = 2 * self.n, 0
        return (n > self.edges) - (n < -self.edges)


class Press:
    """basma suresi -> olay. feed() yalniz an kaydeder (GPIO is parcacigi), olaylar poll()'dan cikar (ana dongu)"""

    def __init__(self):
        self.down = self.up = None                     # basildigi ve birakildigi an
        self.fired = False

    def feed(self, down, t):
        if not down:
            self.up = t if self.down is not None else None
        elif self.down is None:
            self.down, self.up, self.fired = t, None, False
        elif self.up is not None and t - self.up < BOUNCE:
            self.up = None                             # kontak titredi, hala basili

    def left(self, t):
        """kapanmaya kalan sn; geri sayim yoksa None"""
        if self.down is None or self.up is not None or self.fired or t - self.down < WARN:
            return None
        return max(0.0, OFF - (t - self.down))

    def poll(self, t):
        if self.down is None:
            return None
        if self.up is None:
            if not self.fired and t - self.down >= OFF:
                self.fired = True
                return "off"
            return None
        if t - self.up < BOUNCE:
            return None
        held, fired, self.down, self.up = self.up - self.down, self.fired, None, None
        if fired or held < BOUNCE or held >= WARN:
            return None
        return "hold" if held >= HOLD else "press"


class Crown:
    def __init__(self, cfg, clock=time.monotonic):
        from gpiozero import DigitalInputDevice
        self.clock, self.sign, self.press, self._steps, self._dev = clock, -1 if cfg.crown_reverse else 1, Press(), deque(), []
        try:
            for name, pin in (("a", cfg.pin_crown_a), ("b", cfg.pin_crown_b), ("p", cfg.pin_crown_press)):
                self._dev.append(DigitalInputDevice(pin, pull_up=True))
            self._ab = {"a": int(self._dev[0].value), "b": int(self._dev[1].value)}
            self.turn = Turn(cfg.crown_edges, (self._ab["a"], self._ab["b"]))
            for name, d in zip("abp", self._dev):
                d.when_activated, d.when_deactivated = partial(self._edge, name, 1), partial(self._edge, name, 0)
        except Exception:
            self.close()
            raise

    def _edge(self, name, on):
        """gpiozero'nun is parcaciginda; kenarlar sirayla gelir, o yuzden pinler yeniden okunmaz"""
        if name == "p":
            self.press.feed(bool(on), self.clock())
            return
        self._ab[name] = on
        k = self.turn.feed(self._ab["a"], self._ab["b"])
        if k:
            self._steps.append(k * self.sign)

    def events(self):
        """son cagridan beri: [("turn", +1), ("press", 0), ...]"""
        out = []
        while self._steps:
            out.append(("turn", self._steps.popleft()))
        e = self.press.poll(self.clock())
        return out + [(e, 0)] if e else out

    def left(self):
        return self.press.left(self.clock())

    def close(self):
        for d in self._dev:
            try:
                d.close()
            except Exception:
                pass
