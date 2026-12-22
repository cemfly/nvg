"""0.6 cekirdegi ve izleyicisi: dogruluk, nesne koruma, hayalet, pozlama degisimi, egitim esiyle esitlik"""
import numpy as np
import pytest

from nvg import core as C
from nvg import track
from nvg.config import ROOT

TABLE = C.load_table(ROOT / "models/nvg_tablo.npz")
K, R = C.noise()


def _scene(n=420, seed=5):
    """yumusatilmis rastgele doku + kenarlar (DN)"""
    rng = np.random.default_rng(seed)
    from nvg.pipeline import box_blur
    t = box_blur(np.float32(rng.normal(0, 1, (n, n))), 7) * 14 + box_blur(np.float32(rng.normal(0, 1, (n, n))), 21) * 60
    t += 8 * (np.add.outer(np.arange(n) // 37, np.arange(n) // 29) % 2)
    return np.float32(np.maximum(t + 8, 0))


def _look(big, y, x, th=0.0, zm=0.0, sy=0.0, sx=0.0):
    iy, ix = int(np.floor(y)), int(np.floor(x))
    return track.resample(big[80 + iy:344 + iy, 80 + ix:344 + ix], *track.pose6(y - iy, x - ix, th, zm, sy, sx))[12:252, 12:252]


def _noisy(s, rng, k=K, r=R):
    return np.float32(s + rng.normal(0, 1, s.shape) * np.sqrt(k * np.maximum(s, 0) + r * r))


def test_tracker_is_subpixel_and_sees_roll():
    rng, big = np.random.default_rng(0), _scene()
    m = C.vst(_look(big, 0, 0), K, R) + np.float32(rng.normal(0, .2, (240, 240)))
    for y, x, th in ((3.3, -7.6, 0.0), (-11.45, 4.2, .012), (.3, .2, -.006)):
        c = C.vst(_noisy(_look(big, y, x, th), rng), K, R)
        t = track.Tracker()
        p = t.find(m, c, np.full_like(m, .04))
        assert t.lost == 0
        assert abs(p[0] + y) < .15 and abs(p[1] + x) < .15                              # kamera saga: icerik sola
        assert abs(p[2] + th) < .0015 and abs(p[4] - th) < .0015 and max(abs(p[3]), abs(p[5])) < .0015


def test_tracker_survives_rolling_shutter():
    """donerken alt satirlar kaymis okunur (15 derece/sn'de kenarda 0.8 piksel): orta yine dogru oturmali"""
    rng, big = np.random.default_rng(8), _scene()
    m = C.vst(_look(big, 0, 0), K, R) + np.float32(rng.normal(0, .15, (240, 240)))
    c = C.vst(_noisy(_look(big, 1.2, 5.6, sx=.0063, sy=-.002), rng), K, R)
    p = track.Tracker().find(m, c, np.full_like(m, .02))
    assert abs(p[0] + 1.2) < .2 and abs(p[1] + 5.6) < .2 and abs(p[2]) < .005


def test_tracker_does_not_invent_motion_in_flat_dark():
    rng, t = np.random.default_rng(1), track.Tracker()
    m = np.float32(rng.normal(40, .15, (240, 240)))
    for _ in range(8):
        assert t.find(m, np.float32(rng.normal(40, 1, m.shape)), np.full_like(m, .02)) == track.STILL


def test_static_noise_falls_and_moving_view_stays_sharp():
    rng, big = np.random.default_rng(2), _scene()
    for v in (0.0, .37):                                   # duran ve piksel alti hizla kayan goruntu
        c = C.Core(TABLE)
        for i in range(45):
            ref = _look(big, v * i, -v * i)
            out = c.step(_noisy(ref, rng))
        by, bx = c.base[:2]
        ref = _look(big, v * 44 + by, -v * 44 + bx)        # cikti hafiza izgarasinda: en cok yarim piksel fark
        e = (out - ref)[20:-20, 20:-20].std()
        assert e < (.42 if v == 0 else .8) and e < .35 * np.sqrt(K * ref.mean() + R * R) * (1 if v == 0 else 2)


@pytest.mark.parametrize("bg", [3.0, 30.0, 100.0, 400.0])
def test_moving_person_is_not_erased(bg):
    """Lite 3'un hatasi: 30 DN ustu zeminde yuruyen insan %5-10'a iniyordu"""
    rng = np.random.default_rng(3)
    sd = np.sqrt(K * bg + R * R)
    a, b = C.Core(TABLE), C.Core(TABLE)
    a.tracker.find = b.tracker.find = lambda *_: track.STILL
    got = []
    for i in range(40):
        n, p = np.float32(bg + rng.normal(0, sd, (240, 240))), np.zeros((240, 240), np.float32)
        x = 40 + 2 * max(0, i - 15)
        p[100:130, x:x + 8] = 3 * sd
        d = a.step(n + p) - b.step(n)
        if i > 22:
            got.append(d[100:130, x:x + 8].mean() / (3 * sd))
    assert np.mean(got) > .85


def test_left_place_does_not_keep_a_ghost():
    rng, (a, b) = np.random.default_rng(4), (C.Core(TABLE), C.Core(TABLE))
    for c in (a, b):
        c.tracker.find = lambda *_: track.STILL
    for i in range(70):
        n, p = np.float32(5 + rng.normal(0, R, (240, 240))), np.zeros((240, 240), np.float32)
        if i < 45:
            p[90:120, 100:112] = 2.5 * R
        d = a.step(n + p) - b.step(n)
    assert abs(d[92:118, 102:110].mean()) < .08 * 2.5 * R


def test_bright_window_leaves_no_residue():
    """cok parlak pencere gecip gidince arkasinda leke kalmamali"""
    rng = np.random.default_rng(9)
    big = np.full((560, 560), 4.0, np.float32)
    big[::9, :] = 7
    win = np.kron(rng.uniform(300, 3800, (12, 10)), np.ones((5, 5)))
    big[150:210, 120:170] = win
    c, worst = C.Core(TABLE), []
    for i in range(60):
        x = -40 + 3.3 * min(i, 45)                          # pencere sola dogru cikar
        s = np.maximum(_look(big, 0, x), 0)
        out = c.step(_noisy(s, rng))
        if i > 50:
            d = np.abs(C.vst(out, K, R) - C.vst(_look(big, c.base[0], x + c.base[1]), K, R))[10:-10, 10:-10]
            worst.append(np.percentile(d, 99.9))
    assert np.max(worst) < 4                                 # gurultu biriminde; tek kare gurultusu 1


def test_recovers_quickly_after_a_sudden_turn():
    """donus sirasindaki bulanik kareler hafizada kalip durunca goruntuyu yumusatmasin. Olculen (6 tohum): kuralla
    0.62-0.64, kuralsiz 0.73-0.74; bulanikligi esitlemeyen eski izleyiciyle 0.64-0.88. Genis kapi (agsiz) kuralsizi da
    0.69'a indirdi, kuralli ayni kaldi"""
    rng, big = np.random.default_rng(11), _scene(620)
    pos = [0.0] * 20 + [14.0 * i for i in range(1, 9)] + [112.0] * 8
    err = {}
    for rule in (True, False):
        r, c = np.random.default_rng(11), C.Core(TABLE)
        if not rule:
            c._match_blur = lambda share: None
        for i, x in enumerate(pos):
            v = x - pos[i - 1] if i else 0.0
            s = sum(_look(big, 0, x - 60 + v * u) for u in (-.5, -.25, 0, .25, .5)) / 5
            out = c.step(_noisy(np.maximum(s, 0), r), share=1.0)
        ref = _look(big, c.base[0], 52 + c.base[1])
        err[rule] = float((out - ref)[20:-20, 20:-20].std())
    assert err[True] < .66 and err[True] < .94 * err[False]


def test_single_changed_pixel_is_adopted():
    """tek piksellik kalici guclu degisim (uzaktaki isik) komsusu yok diye sonsuza dek gurultulu kalmasin"""
    rng, c = np.random.default_rng(10), C.Core(TABLE)
    c.tracker.find = lambda *_: track.STILL
    for i in range(60):
        s = np.full((240, 240), 5.0, np.float32)
        s[120, 120] += 30 * (i >= 25)
        c.step(_noisy(s, rng))
    assert C.unvst(c.mem, K, R)[120, 120] > 28 and c.var[120, 120] < .2


def test_exposure_change_keeps_memory_and_brightness():
    """66 ms'den 33 ms'ye ve 22x'ten 11x'e gecis: hafiza silinmez, goruntu sicramaz"""
    rng, s = np.random.default_rng(6), _look(_scene(), 0, 0)
    c = C.Core(TABLE)
    for _ in range(30):
        a = c.step(_noisy(s, rng))
    v = float(c.var.mean())
    for us, g in ((33000.0, C.REF_GAIN), (33000.0, 10.9)):
        e = C.exposure_scale(us, g)
        k, r = C.noise(g, e)
        b = c.step(_noisy(s, rng, k, r), k, r)
        assert abs(b.mean() / a.mean() - 1) < .02 and np.abs(b - a)[20:-20, 20:-20].std() < 1.0
        assert float(c.var.mean()) < 2 * v


def test_bad_table_is_rejected(tmp_path):
    for bad in ({"version": 2, "weights": TABLE}, {"version": 3, "weights": TABLE[:, :-1]}, {"version": 3, "weights": TABLE - 2}):
        np.savez(tmp_path / "t.npz", **bad)
        with pytest.raises(ValueError):
            C.load_table(tmp_path / "t.npz")


def test_training_twin_matches_numpy():
    torch = pytest.importorskip("torch")
    from ai import core_model as T
    from nvg.net import Net
    torch.manual_seed(0)
    net = T.Net(16, 32)
    for p in net.parameters():
        torch.nn.init.normal_(p, 0, .03)
    rng, big = np.random.default_rng(7), _scene()
    t = lambda a: torch.from_numpy(np.array(a, np.float32))[None, None]                   # noqa: E731
    with torch.no_grad():
        for use in (None, net):
            c = C.Core(TABLE, None if use is None else Net(lambda x: torch.tanh(net(torch.from_numpy(x))).numpy()))
            for i in range(6):
                c.step(_noisy(_look(big, .6 * i, 1.3 * i), rng))
            cur, mem, var, hold, hid = C.vst(_noisy(_look(big, 4, 8), rng), K, R), c.mem.copy(), c.var.copy(), c.hold.copy(), c.hid.copy()
            pose = (.3, -.2, .002, .001)
            six = track.pose6(*pose)
            assert np.abs(T.resample(t(cur), torch.tensor([pose]))[0, 0].numpy() - track.resample(cur, *six)).max() < 2e-3
            assert np.abs(T.place(t(cur), torch.tensor([pose]))[0, 0].numpy() - track.place(cur, *six)).max() < 5e-3
            assert np.array_equal(T.shift(t(cur), torch.tensor([[3, -5]]), t(mem))[0][0, 0].numpy(), __import__("nvg.pipeline", fromlist=["x"]).shift_fill(cur, 3, -5, mem))
            o, m, v, h, hd = T.step(use, t(cur), t(mem), t(var), t(hold), torch.from_numpy(hid)[None], torch.tensor(2 * R / K).view(1, 1, 1, 1), torch.tensor(1.2).view(1, 1, 1, 1))
            lit = C.vst(C.unvst(cur, K, R) * np.linspace(.97, 1.02, 240)[:, None], K, R)
            want = C.match_light(mem, lit, var, K, R)
            got = T.match_light(t(mem), t(lit), t(var), *(torch.tensor(v).view(1, 1, 1, 1) for v in (K, R)))
            assert all(np.abs(g[0, 0].numpy() - w).max() < 2e-3 for g, w in zip(got, want)) and np.abs(want[1] - lit).max() > .05
            g0 = C.gate(cur, mem, var, 2 * R / K, 1.2)
            dg, ds, dr, h2 = c.net(cur, mem, var, g0, hold, hid) if use is not None else (0., 0., 0., hid)
            f, nv, m2, v2, hold2 = C.fuse(cur, mem, var, hold, g0, dg, ds)
            f = f + np.sqrt(nv) * np.clip(dr - C.lut_correction(f, np.sqrt(nv), TABLE), -C.R_MAX, C.R_MAX)
            for x, y in ((m, m2), (v, v2), (h, hold2)):
                assert np.abs(x[0, 0].numpy() - y).max() < 2e-3
            assert np.abs(hd[0].numpy() - h2).max() < 2e-3
            assert np.percentile(np.abs(o[0, 0].numpy() - f), 99.9) < 2e-3               # tablo hucre siniri yuvarlamasi haric
