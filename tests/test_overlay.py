import numpy as np

from nvg.overlay import FONT, Overlay, render, text


def test_text():
    assert text("memory", 14.97) == "HAFIZA 15 FPS"
    assert text("deep", None) == "DERIN"
    assert text("normal", 20.0) == "NORMAL 20 FPS"


def test_all_labels_have_glyphs():
    for m in ("normal", "ai", "deep", "memory"):
        for ch in text(m, 15):
            assert ch in FONT


def test_render_size():
    m = render("AB", scale=2)
    assert m.shape == (10, 14)           # (3+1+3) sutun x2, 5 satir x2


def test_draw_inside_round_screen_and_only_text_changes():
    o = Overlay(scale=2)
    f = np.full((240, 240), 0x1234, dtype=">u2")
    o.draw(f, text("memory", 15))
    ys, xs = np.nonzero(f != 0x1234)
    assert len(ys) > 0
    r = np.hypot(ys - 119.5, xs - 119.5)
    assert r.max() < 118                 # yuvarlak ekranin icinde
    assert ys.min() > 180                # altta
    assert set(np.unique(f[f != 0x1234])) <= {0, 0x07E0}


def test_draw_on_rotated_view():
    o = Overlay()
    f = np.zeros((240, 240), dtype=">u2")
    v = np.rot90(f)                      # yerinde yazabilmeli (kopya degil)
    o.draw(v, "YZ")
    assert (f == 0x07E0).any()
