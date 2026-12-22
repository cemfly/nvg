"""v4.1 kumandasi: tac, IR, pil, kapatma, parlaklik. Hepsi sahte aygitla; gercek donanimda denenmedi"""
import math

import numpy as np
import pytest

from nvg import controls as K
from nvg import power
from nvg.battery import Battery, convert
from nvg.config import Config
from nvg.crown import OFF, Press, Turn
from nvg.display import GC9A01, SOFT_MIN, dim_table

CW = [(1, 0), (1, 1), (0, 1), (0, 0)]


# ---- tac
def test_turn_counts_one_step_per_click_in_both_directions():
    t = Turn(4)
    assert [t.feed(*s) for s in CW * 3] == [0, 0, 0, 1] * 3
    assert sum(t.feed(*s) for s in [(0, 1), (1, 1), (1, 0), (0, 0)] * 5) == -5
    half = Turn(2)                                                # 30 kademe / 15 darbe: her yarim turda bir
    assert [half.feed(*s) for s in CW] == [0, 1, 0, 1]
    with pytest.raises(ValueError):
        Turn(3)


def test_turn_ignores_bounce_and_forgets_missed_edges():
    t = Turn(4)
    assert sum(t.feed(*s) for s in [(1, 0), (0, 0), (1, 0), (0, 0)]) == 0                                # sicrama
    assert sum(t.feed(*s) for s in [(1, 0), (0, 0), (1, 0), (1, 1), (1, 0), (1, 1), (0, 1), (0, 0)]) == 1  # kademe icinde sicrama
    assert sum(t.feed(*s) for s in [(1, 0), (1, 1), (0, 0)]) == 0                                         # iki kenar kacti: sayma
    assert sum(t.feed(*s) for s in CW) == 1                                                               # ve sonrakini bozma
    rng, t, n = np.random.default_rng(0), Turn(4), 0
    for _ in range(200):                                          # her kenarda rastgele 0-3 kez titreyen kontak
        for i, s in enumerate(CW):
            prev = CW[i - 1]
            for _ in range(rng.integers(0, 4)):
                n += t.feed(*s) + t.feed(*prev)
            n += t.feed(*s)
    assert n == 200


def test_press_lengths():
    def run(edges, end):
        p, out, t = Press(), [], 0.0
        while t < end:
            for at, down in edges:
                if t <= at < t + .01:
                    p.feed(down, at)
            out += [e for e in [p.poll(t)] if e]
            t += .01
        return out
    assert run([(.1, 1), (.3, 0)], 1) == ["press"] and run([(.1, 1), (1.6, 0)], 2) == ["hold"]
    assert run([(.1, 1), (3.5, 0)], 6) == []                      # geri sayimda birakti: vazgecti
    assert run([(.1, 1), (9, 0)], 10) == ["off"]                  # bir kez; birakinca baska olay yok
    assert run([(.1, 1), (.11, 0), (.12, 1), (1.5, 0)], 2) == ["hold"]                   # basarken titredi
    assert run([(.1, 1), (.8, 0), (.815, 1), (1.6, 0)], 2) == ["hold"]                   # ortada bir an koptu
    assert run([(.1, 1), (.115, 0)], 1) == []                     # parazit
    p = Press()
    p.feed(1, 0)
    assert p.left(1) is None and p.left(3) == pytest.approx(OFF - 3)


class Crown:
    def __init__(self):
        self.q, self.hold = [], None

    def events(self):
        out, self.q = self.q, []
        return out

    def left(self):
        return self.hold

    def close(self):
        pass


class Lcd:
    def __init__(self):
        self.levels = []

    def set_brightness(self, v):
        self.levels.append(v)


class Dev:
    made = []

    def __init__(self, pin, **k):
        self.pin, self.value = pin, 0
        Dev.made.append(self)

    def on(self):
        self.value = 1

    def off(self):
        self.value = 0

    close = off


@pytest.fixture
def gpio(monkeypatch):
    import sys
    import types
    Dev.made = []
    monkeypatch.setitem(sys.modules, "gpiozero", types.SimpleNamespace(DigitalOutputDevice=Dev, PWMOutputDevice=Dev))


class Clock:
    t = 100.0

    def __call__(self):
        return self.t


def _ctl(**k):
    clock, crown, lcd = Clock(), Crown(), Lcd()
    return K.Controls(Config(brightness=.5), lcd, lambda *_: None, crown, clock=clock, **k), crown, lcd, clock


def test_crown_changes_brightness_in_even_steps_and_stops_at_the_ends():
    c, crown, lcd, clock = _ctl()
    assert lcd.levels == [pytest.approx(.49, abs=.01)] and c.step() is None
    r = np.array(K.LEVELS[1:]) / K.LEVELS[:-1]
    assert K.LEVELS[0] <= .02 and K.LEVELS[-1] == 1 and np.all(np.abs(r - 1 / .7) < .05)
    crown.q = [("turn", -1), ("turn", -1), ("turn", 1)]
    assert c.step() == "ISIK 9" and lcd.levels[-1] == pytest.approx(.343) and len(lcd.levels) == 2      # karede bir kez
    crown.q = [("turn", 1)] * 40
    c.step()
    assert lcd.levels[-1] == 1.0
    crown.q = [("turn", -1)] * 99
    c.step()
    assert lcd.levels[-1] == K.LEVELS[0]
    clock.t += K.SAY + .1
    assert c.step() is None                                       # yazi kalkar, mod yazisi doner


def test_long_press_shows_a_countdown_and_powers_off():
    c, crown, _, _ = _ctl()
    crown.hold = 1.4
    assert c.step() == "KAPANIYOR 2" and c.off is None
    crown.hold, crown.q = None, [("off", 0)]
    c.step()
    assert c.off == "tac"
    c.failed()
    assert c.off is None and c.step() == "KAPANMADI"


def test_ir_lamp_limits_follow_the_resistor(gpio):
    clock = Clock()
    lamp = K.Lamp(12, 1.0, 22, clock)
    assert lamp.set(True) and Dev.made[-1].value == 1
    clock.t += 1e5
    assert not lamp.expired() and lamp.lit                        # 22 ohm: surekli
    lamp = K.Lamp(12, 1.0, 10, clock)
    assert lamp.set(True) and Dev.made[-1].value == .6            # 10 ohm: guc kirpilir
    clock.t += 121
    assert lamp.expired() and not lamp.lit and Dev.made[-1].value == 0 and not lamp.expired()
    assert not lamp.set(True)                                     # soguyor
    clock.t += 121
    assert lamp.set(True)
    assert K.Lamp(12, .3, 10, clock).limit is None
    with pytest.raises(ValueError):
        K.Lamp(12, .1, 4.7, clock)
    lamp.close()
    assert Dev.made[-2].value == 0


def test_hold_toggles_ir(gpio):
    lamp = K.Lamp(12)
    c, crown, _, _ = _ctl(lamp=lamp)
    crown.q = [("hold", 0)]
    assert c.step() == "IR ACIK" and lamp.lit
    crown.q = [("hold", 0)]
    assert c.step() == "IR KAPALI" and not lamp.lit
    c, crown, _, _ = _ctl()
    crown.q = [("hold", 0)]
    assert c.step() == "IR YOK"


# ---- pil
def _drain(b, clock, p0, p1, minutes, v=3.7):
    n = int(minutes * 12)
    for i in range(n):
        b.read = lambda p=p0 + (p1 - p0) * i / n: (v, p)
        clock.t += 5
        b.poll()


def test_battery_states_and_time_left():
    clock = Clock()
    b = Battery(None, clock=clock, log=lambda *_: None)
    _drain(b, clock, 80, 76, 10)                                  # 10 dk'da %4: (76-7)/0.4 = ~172 dk
    assert b.state == "ok" and b.minutes == pytest.approx(172, rel=.05)
    _drain(b, clock, 20.5, 19.5, 5)
    assert b.state == "low"
    _drain(b, clock, 21, 22, 2)
    assert b.state == "low"                                       # %23'e kadar geri donmez
    _drain(b, clock, 24, 24, 2)
    assert b.state == "ok"
    _drain(b, clock, 6.5, 6.5, 1)
    assert b.state == "off"


def test_one_voltage_dip_does_not_shut_down_but_a_weak_cell_does():
    clock = Clock()
    b = Battery(None, clock=clock, log=lambda *_: None)
    _drain(b, clock, 50, 50, 1)
    b.read = lambda: (3.1, 50)
    b.poll(), b.poll()
    assert b.state == "ok"
    b.read = lambda: (3.6, 50)
    b.poll()
    b.read = lambda: (3.2, 45)                                    # yuzde iyi gorunse de hucre cokuyor
    [b.poll() for _ in range(3)]
    assert b.state == "off"


def test_unreadable_gauge_is_not_a_low_battery():
    logs, b = [], Battery(lambda: (3.8, 60), clock=Clock(), log=None)
    b.log = logs.append
    b.poll()
    for bad in (lambda: 1 / 0, lambda: (0.0, 0.0), lambda: (5.1, 255.0)):
        b.read = bad
        b.poll()
    assert b.state is None and len(logs) == 1
    c, crown, _, _ = _ctl(battery=b)
    crown.q = [("press", 0)]
    assert c.step() == "PIL OLCULMUYOR" and c.off is None
    assert convert(0xC000, 0x3280) == (pytest.approx(3.84, abs=.01), 50.5)


def test_empty_battery_counts_down_and_can_be_postponed():
    b = Battery(None, clock=Clock(), log=lambda *_: None)
    b.state, b.percent, b.volts = "low", 18.4, 3.6
    c, crown, _, clock = _ctl(battery=b)
    assert c.step() == "PIL %18"
    clock.t += 5
    assert c.step() is None                                       # hatirlatma dakikada bir
    b.state = "off"
    assert c.step() == "PIL BITTI 30"
    clock.t += 10
    crown.q = [("press", 0)]
    assert c.step() == "ERTELENDI" and c.off is None
    clock.t += K.LATER + 1
    assert c.step() == "PIL BITTI 30"
    clock.t += K.GRACE + .1
    c.step()
    assert c.off == "pil"
    c.failed()
    clock.t += 5
    c.step()
    assert c.off is None                                          # izin yoksa her karede denemez
    b.state, clock.t = "ok", clock.t + 1000
    assert c.step() is None


# ---- kapatma
def test_power_off_reports_failure_and_lets_the_program_go_on(tmp_path):
    class R:
        returncode, stderr = 1, "sudo: a password is required\n"
    stop, logs = tmp_path / "nvg_dur", []
    assert not power.off(logs.append, lambda *a, **k: R, stop) and not stop.exists() and "password" in logs[0]
    R.returncode = 0
    calls = []
    assert power.off(logs.append, lambda a, **k: calls.append(a) or R, stop) and stop.exists() and calls == [["sudo", "-n", "/usr/sbin/poweroff"]]
    assert power.ready(lambda *a, **k: R) and not power.ready(lambda *a, **k: 1 / 0)


# ---- parlaklik
class PWMOutputDevice(Dev):
    pass


def test_low_brightness_uses_the_colour_table_below_the_flicker_limit():
    lcd = GC9A01.__new__(GC9A01)
    lcd.bl = PWMOutputDevice(18)
    lcd.set_brightness(.5)
    assert lcd.bl.value == .5 and lcd.dim is None
    lcd.set_brightness(.02)
    assert lcd.bl.value == SOFT_MIN and lcd.dim is not None
    green = int(lcd.dim[0x07E0]) >> 5 & 63
    assert (green / 63) ** 2.2 * SOFT_MIN == pytest.approx(.02, rel=.06) and lcd.dim[0] == 0
    lcd.set_brightness(0)
    assert lcd.bl.value == 0 and lcd.dim is None
    t = dim_table(.5)
    assert np.all(np.diff((t[np.arange(64) << 5].astype(int) >> 5) & 63) >= 0) and np.array_equal(dim_table(1.0), np.arange(65536))


def test_hardware_pwm_finds_its_channel(tmp_path):
    from nvg.pwm import HardPwm
    for board, pin, ch in (("fe20c000.pwm", 18, 0), ("1f00098000.pwm", 18, 2), ("1f00098000.pwm", 13, 1)):
        root = tmp_path / f"{board}{pin}"
        real = root / "devices" / board / "pwm/pwmchip0"
        (real / f"pwm{ch}").mkdir(parents=True)
        (root / "class").mkdir()
        try:
            (root / "class/pwmchip0").symlink_to(real, target_is_directory=True)
        except OSError:
            pytest.skip("bu sistemde baglanti olusturulamiyor")
        p = HardPwm(pin, 5000, root / "class")
        p.value = .02
        got = {n: int((real / f"pwm{ch}" / n).read_text()) for n in ("period", "duty_cycle", "enable")}
        assert got == {"period": 200000, "duty_cycle": 4000, "enable": 1}
        p.close()
        assert (real / f"pwm{ch}/enable").read_text() == "0"
    with pytest.raises(OSError):
        HardPwm(18, root=tmp_path / "bos")                        # overlay yok: cagiran yazilim PWM'ine doner


def test_missing_devices_never_stop_the_picture(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "gpiozero", None)            # import hatasi
    monkeypatch.setattr(power, "ready", lambda *a: False)
    logs = []
    c = K.build(Config(crown=True, ir=True, battery=True, i2c_bus=97), Lcd(), logs.append)
    assert c.step() is None and c.crown is c.lamp is c.battery is None and len(logs) == 4 and "KAPATMA IZNI YOK" in logs[-1]
    assert K.build(Config(), Lcd(), logs.append) is None
    assert math.isfinite(c.level)
