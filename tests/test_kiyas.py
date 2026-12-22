import json

import numpy as np
import pytest

from nvg import core as C
from tests.test_core import _look, _noisy, _scene


def test_compare_page_from_a_recording(tmp_path):
    """kayit -> sayfa: uc hat da butun kareleri gorur, goruntuler gercekten farkli hatlardan gelir"""
    pytest.importorskip("PIL")
    pytest.importorskip("onnxruntime")
    from tools import kiyas
    rng, big = np.random.default_rng(0), _scene()
    dn = np.stack([_noisy(_look(big, 0, .6 * i), rng) for i in range(12)]).astype(np.float16)
    md = np.array([(5 + i / 15, C.REF_US, C.REF_GAIN, 66666) for i in range(12)])
    np.savez(tmp_path / "ham.npz", dn=dn, md=md)
    html = kiyas.compare(tmp_path / "ham.npz", log=lambda *_: None).read_text(encoding="utf-8")
    d = json.JSONDecoder().raw_decode(html[html.index("const D=") + 8:])[0]
    assert len(d["hat"]) == 3 and all(len(h["k"]) == 12 for h in d["hat"]) and len(d["t"]) == len(d["not"]) == 12
    assert d["hat"][0]["k"][-1] != d["hat"][1]["k"][-1] != d["hat"][2]["k"][-1] and abs(d["t"][-1] - 11 / 15) < .01
