"""olcum: ozetin sayilari bilinen bir kosudan dogru cikiyor mu, canli dongu dosyalari yaziyor mu"""
import json

import numpy as np
import pytest

from nvg import measure as M
from nvg.config import Config
from tests.test_engine import _Cam, _main


def _run(n=400, fps=20.0, lost=(), late=(), drift=0.0):
    """bilinen kosu: kare 2 ms'de alinir, 5 ms toplama, 30 ms isleme, 1 ms renk, 26 ms SPI. lost: kameradan alinamayan,
    late: ekrana yetismeyen kareler"""
    r, k = [], 0
    for i in range(n):
        if i in lost:
            continue
        s = 100 + i / fps * (1 + drift * i / n)
        t = s + np.cumsum([-.010, .012, .005, .030, .001, .000, .026])
        r.append((k, s, 1000 / fps, 40, 22, *t, float(i % 2), 12.0 if i % 2 else np.nan, 0, 1.0, 2.0))
        if i in late:
            r[-1] = (*r[-1][:10], np.nan, np.nan, *r[-1][12:])
        k += 1
    return np.array(r, np.float64)


def test_summary_of_a_known_run():
    s = M.summary(_run(), [], 0.0)
    assert s["kare"] == 400 and s["kacan_kare"] == 0 and s["ekranda_atlanan"] == 0
    for k in ("sensor_fps", "islenen_fps", "ekran_fps", "fps_ilk_ceyrek", "fps_son_ceyrek"):
        assert s[k] == pytest.approx(20, abs=.01), k
    assert s["gecikme"]["ort"] == s["gecikme"]["p99"] == pytest.approx(64, abs=.01)              # -10+12+5+30+1+0+26
    want = {"bekleme": 12, "ham toplama": 5, "isleme": 30, "renk + yazi": 1, "ekran sirasi": 0, "SPI": 26}
    assert {k: round(v["p50"], 3) for k, v in s["asama"].items()} == want
    assert s["ag"]["acik_yuzde"] == 50 and s["ag"]["ms"]["p50"] == 12


def test_lost_and_undisplayed_frames_are_counted():
    s = M.summary(_run(lost={10, 11, 50}, late={100, 101, 200, 300}), [], 0.0)
    assert s["kare"] == 397 and s["kacan_kare"] == 3 and s["ekranda_atlanan"] == 4
    assert s["sensor_fps"] == pytest.approx(20, abs=.01) and s["islenen_fps"] < 19.9 and s["ekran_fps"] < s["islenen_fps"]
    assert s["kare_araligi"]["en_cok"] == pytest.approx(150, abs=.1)
    slow = M.summary(_run(drift=.5), [], 0.0)
    assert slow["fps_son_ceyrek"] < .8 * slow["fps_ilk_ceyrek"]                                  # yavaslayan kosu gorunur


def test_warm_up_is_excluded_and_short_runs_do_not_crash():
    assert M.summary(_run(), [], 110.0)["kare"] == pytest.approx(200, abs=2)
    assert "hata" in M.summary(_run(2), [], 0.0) and "YAPILAMADI" in M.text(M.summary(_run(2), [], 0.0))


def test_system_part_and_text():
    base = {"mesgul": 0.0, "toplam": 0.0, "surec": 0.0, "bellek_mb": 200.0, "bos_mb": 3000.0, "isi": 50.0, "mhz": 1800.0}
    sysrows = [(100.0 + i, {**base, "mesgul": 180.0 * i, "toplam": 400.0 * i, "surec": 1.2 * i, "bellek_mb": 200 + i / 360, "isi": 50 + i / 40}) for i in range(400)]
    s = M.summary(_run(8000), sysrows, 0.0)
    q = s["sistem"]
    assert q["islemci_yuzde"] == pytest.approx(45) and q["surec_yuzde"] == pytest.approx(120)
    assert q["bellek_artisi_mb_saat"] == pytest.approx(10, rel=.01) and q["isi_en_cok"] == pytest.approx(59.975)
    s["kisma"] = 0x50005
    t = M.text(s)
    assert "SU AN DUSUK VOLTAJ" in t and "dusuk voltaj oldu" in t and "%95" in t and "MB/saat" in t
    s["kisma"] = 0
    assert "0x0" in M.text(s)


def test_live_loop_measures_and_exits(monkeypatch, capsys, tmp_path):
    """sahte kamera ve ekranla bastan sona: sure dolunca kendisi cikar, dosyalari yazar"""
    monkeypatch.setattr(M.Path, "home", staticmethod(lambda: tmp_path))

    class Endless(_Cam):
        frames = 10 ** 9
    code, out = _main(monkeypatch, capsys, Endless, args=("--set=measure=1.2",))
    d = tmp_path / "nvg_olcum" / "001"
    s = json.loads((d / "ozet.json").read_text(encoding="utf-8"))
    assert code == 0 and "=== OLCUM" in out and s["kare"] > 5 and s["bilgi"]["hat"] == "0.6"
    assert s["asama"]["isleme"]["p50"] > 0 and s["ekran_fps"] > 0
    lines = (d / "kareler.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == list(M.COLS) and len(lines) > s["kare"] and (d / "ozet.txt").exists()


def test_tape_stores_what_the_engine_saw(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(M.Path, "home", staticmethod(lambda: tmp_path))

    class Endless(_Cam):
        frames = 10 ** 9
    code, _ = _main(monkeypatch, capsys, Endless, args=("--set=tape=1",))
    with np.load(tmp_path / "nvg_olcum" / "001" / "ham.npz") as z:
        assert code == 0 and z["dn"].dtype == np.float16 and z["dn"].shape[1:] == (240, 240) and len(z["dn"]) == len(z["md"]) > 3
        assert z["md"][0, 1] == 66351 and np.all(np.diff(z["md"][:, 0]) > 0)


def test_measuring_is_off_by_default():
    assert Config().measure == Config().tape == 0
