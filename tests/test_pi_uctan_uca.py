"""Programin kendisi, sahte Pi kitapliklariyla ayri surecte (tests/sahte_pi): kamera acilisi, ham bicim, ekran surucusu,
olcum ve tools/pi_06.sh. Gercek donanimi KANITLAMAZ; yazim hatasini, yanlis cagriyi ve kapanmayan sureci yakalar"""
import json
import os
import re
import shutil
import subprocess
import sys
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
    assert (pi.home / "eski.txt").read_text().strip() == "acildi"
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
