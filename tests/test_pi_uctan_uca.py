"""Programin kendisi, sahte Pi kitapliklariyla ayri surecte (tests/sahte_pi): kamera acilisi, ham bicim, ekran surucusu,
olcum ve tools/pi_06.sh. Gercek donanimi KANITLAMAZ; yazim hatasini, yanlis cagriyi ve kapanmayan sureci yakalar"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Pi betikleri Linux'ta")


def _env(home, **k):
    return {**os.environ, "HOME": str(home), "PYTHONPATH": os.pathsep.join([str(ROOT / "tests/sahte_pi")] + [p for p in sys.path if p]), "PYTHONWARNINGS": "ignore", **k}


def _run(home, *args, timeout=60, **k):
    return subprocess.run([sys.executable, "nvg_v03.py", "--set=raw=1", "--set=core=1", "--set=preview=0", *args], cwd=ROOT, env=_env(home, **k),
                          capture_output=True, text=True, timeout=timeout)


def _last(home):
    return json.loads((sorted((home / "nvg_olcum").iterdir())[-1] / "ozet.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("pi,fmt", [("4", "SBGGR12"), ("5", "SBGGR16")])
def test_program_runs_on_both_boards(tmp_path, pi, fmt):
    r = _run(tmp_path, "--set=measure=2.5", "--set=status_every=10", SAHTE_PI=pi)
    s = _last(tmp_path)
    assert r.returncode == 0 and "Traceback" not in r.stderr, r.stderr[-800:]
    assert f"ham akis: {fmt} 2028x1520" in r.stdout and "ISP karesine" not in r.stdout
    assert s["bilgi"]["hat"] == "0.6" and 12 < s["sensor_fps"] < 18 and s["asama"]["SPI"]["p50"] == pytest.approx(23.3, abs=4)      # 921600 bit / 40 MHz
    assert 30 < s["gecikme"]["p50"] < 200


def test_unplugged_camera_does_not_freeze_the_program(tmp_path):
    """kablo koparsa: kirmizi kare, yeniden deneme; olcum suresi dolunca yine temiz cikis"""
    r = _run(tmp_path, "--set=measure=4", "--set=camera_timeout=0.4", SAHTE_KOPUK="3")
    assert r.returncode == 0 and "kamera hatasi (1): kare yok" in r.stdout and "=== OLCUM" in r.stdout


def test_crown_ir_and_safe_power_off(tmp_path):
    """saga iki kademe, bir kisa basma, IR ac, sonra 5 sn basip kapat: yazilar, pinler, kapatma komutu, temiz cikis"""
    bin_, trace = tmp_path / "bin", tmp_path / "iz.txt"
    bin_.mkdir()
    (bin_ / "sudo").write_text(f'#!/bin/sh\nprintf "%s\\n" "$*" >> {tmp_path}/sudo.txt\n[ "$2" = -l ] || (sleep 1; kill -TERM $PPID) &\nexit 0\n')
    (bin_ / "sudo").chmod(0o755)
    r = _run(tmp_path, "--set=crown=1", "--set=ir=1", "--set=brightness=0.5", "--set=measure=30", SAHTE_IZ=str(trace), PATH=f"{bin_}:{os.environ['PATH']}",
             SAHTE_TAC="1:sag 1.3:sag 1.8:bas:0.2 2.5:bas:1.3 4.5:bas:5.4")
    assert r.returncode == 0 and "Traceback" not in r.stderr, r.stderr[-800:]
    assert "kumanda: tac, IR | kapatma izni var" in r.stdout and "isletim sistemi kapaniyor" in r.stdout
    assert (tmp_path / "sudo.txt").read_text().split("\n")[:2] == ["-n -l /usr/sbin/poweroff", "-n /usr/sbin/poweroff"]
    assert (tmp_path / "nvg_dur").exists()                        # sarmalayici yeniden baslatmaz
    pins = [line.split() for line in trace.read_text().splitlines()]
    assert [float(v) for p, v in pins if p == "18"][:4] == [.5, .49, .7, 1.0] and [v for p, v in pins if p == "12"][:2] == ["1.000", "0.000"]
    assert [float(v) for p, v in pins if p == "18"][-1] == 0      # cikinca ekran karanlik: surgu cekilebilir


def test_two_eyes_run_side_by_side(tmp_path):
    """sol goz ayri surec: kendi pinleri, sagin parlakligi. Sag kapaninca sol surer"""
    if not os.path.isdir("/dev/shm"):
        pytest.skip("/dev/shm yok")
    a = ["--set=raw=1", "--set=core=1", "--set=core_net=", "--set=preview=0", "--set=pair=1", "--set=brightness=0.5"]
    go = lambda side, sec, *more, **k: subprocess.Popen([sys.executable, "nvg_v03.py", *a, f"--set=channel={side}", f"--set=measure={sec}", *more], cwd=ROOT,      # noqa: E731
                                                 env=_env(tmp_path / side, SAHTE_IZ=str(tmp_path / f"{side}.txt"), **k), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (tmp_path / "sag").mkdir(), (tmp_path / "sol").mkdir()
    left, right = go("sol", 8), go("sag", 4, "--set=crown=1", SAHTE_TAC="2:sol 2.3:sol 2.6:sol")
    out = [p.communicate(timeout=60)[0] for p in (right, left)]
    assert right.returncode == left.returncode == 0 and all("=== OLCUM" in o and "Traceback" not in o for o in out), out
    duty = {s: [float(v) for p, v in (x.split() for x in (tmp_path / f"{s}.txt").read_text().splitlines()) if p == pin] for s, pin in (("sag", "18"), ("sol", "13"))}
    last = {s: [v for v in d if v][-1] for s, d in duty.items()}
    assert last["sag"] == last["sol"] == pytest.approx(.168, abs=.001) and duty["sol"][-1] == duty["sag"][-1] == 0


def _old(home, seconds=15):
    """eski surumun biraktigi iz. Betik onu arka planda acar ve beklemeden biter, yazilmasi bir an surebilir"""
    f, end = home / "eski.txt", time.monotonic() + seconds
    while not (f.exists() and f.read_text().strip()) and time.monotonic() < end:
        time.sleep(.05)
    return f.read_text().strip() if f.exists() else "acilmadi"


@pytest.fixture
def pi(tmp_path):
    """~/nvg06 = bu depo; crontab, vcgencmd ve journalctl sahte; acilis satirindaki 'eski surum' bir iz dosyasi birakir"""
    if shutil.which("sh") is None or shutil.which("pgrep") is None or shutil.which("setsid") is None:
        pytest.skip("sh, pgrep, setsid yok")
    if subprocess.run(["pgrep", "-f", r"[n]vg_v03\.py"], stdout=subprocess.DEVNULL).returncode == 0:
        pytest.skip("goruntu programi calisiyor: betik onu durdururdu")
    home, bin_ = tmp_path / "ev", tmp_path / "bin"
    shutil.copytree(ROOT, home / "nvg06", ignore=shutil.ignore_patterns(".git", "3d", "docs", "__pycache__", ".pytest_cache", "olcum"))
    bin_.mkdir()
    old = home / "nvg_calistir_eski.sh"
    old.write_text(f"#!/bin/sh\necho acildi >> {home}/eski.txt\n")
    for name, body in (("crontab", f'echo "@reboot sleep 20 && sh {old}"'), ("vcgencmd", 'echo "throttled=0x0"'), ("journalctl", "true"),
                       ("python3", f'exec "{sys.executable}" "$@"')):
        (bin_ / name).write_text(f"#!/bin/sh\n{body}\n")
        (bin_ / name).chmod(0o755)

    def run(*args, timeout=90):
        return subprocess.run(["sh", str(home / "nvg06/tools/pi_06.sh"), *args], env=_env(home, PATH=f"{bin_}:{os.environ['PATH']}",
                              PYTHONPATH=os.pathsep.join([str(ROOT / "tests/sahte_pi")] + [p for p in sys.path if p and not p.startswith(str(ROOT))])),
                              capture_output=True, text=True, timeout=timeout)
    run.home = home
    return run


def test_measuring_script_restores_the_old_picture(pi):
    r = pi("olcum", "2", "--set", "core_net=")
    assert "=== OLCUM" in r.stdout and "0x0" in r.stdout and "cikis kodu 0" in r.stdout and "eski goruntu geri aciliyor" in r.stdout, r.stdout[-1500:]
    s = _last(pi.home)
    assert s["kisma"] == 0 and not s["bilgi"]["ag"] and "gunluk.txt" in os.listdir(sorted((pi.home / "nvg_olcum").iterdir())[-1])
    assert _old(pi.home) == "acildi"
    assert "FPS" in pi("ozet").stdout


def test_old_version_can_be_measured_too(pi):
    r = pi("olcum05", "2")
    assert "=== OLCUM" in r.stdout, r.stdout[-1500:]
    assert _last(pi.home)["bilgi"]["hat"] == "0.5"


def test_script_help_and_cable_steps(pi):
    r = pi("yok")
    assert r.returncode == 1 and "olcum" in r.stdout and "kalici" in r.stdout
    r = pi("halka", "1")
    assert r.stdout.count("temiz") == 6 and "eski goruntu geri aciliyor" in r.stdout, r.stdout[-800:]


def test_pc_script_and_pi_script_know_the_same_steps():
    """pi_06.ps1 burada calistirilamaz (PowerShell yok); adim adlari, yollar ve kodlama yine de tutmali"""
    ps, sh = ((ROOT / "tools" / n).read_text(encoding="utf-8") for n in ("pi_06.ps1", "pi_06.sh"))
    steps = set(re.search(r"ValidateSet\(([^)]*)\)", ps)[1].replace('"', "").replace(" ", "").split(","))
    known = {x for line in re.findall(r"^  ([a-z0-9|]+)\)", sh, re.M) for x in line.split("|")}
    assert steps - known == {"al", "gonder"} and known <= steps
    assert ps.isascii() and all(ps.count(a) == ps.count(b) for a, b in ("{}", "()", "[]")) and ps.count('"') % 2 == 0
    assert all((ROOT / p).exists() for p in ("docs/OLCUM.md", "tools/kiyas.py", "nvg_v03.py"))
    doc = (ROOT / "docs/OLCUM.md").read_text(encoding="utf-8")
    assert all(f"`{s}" in doc or f"-Adim {s}" in doc for s in steps - {"gonder", "kalici"})
