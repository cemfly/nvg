"""0.6 sinavi: gercek karanlik kayitlar + gercek gurultu + gercege yakin kafa hareketi (piksel alti salinim, el
titremesi, donus, yana yatma, yuruyus sarsintisi, sensorun satir satir okumasi) ve hareketli hedefler. Bir model yalniz 'temizlik' ile
secilmez: hareket kapisi kapali bir suzgec en temiz gorunur ama yuruyen insani siler (22 Ara 2026).

  python -m ai.exam                       (cekirdek, Pi'deki 294K ile karsilastirmali)
  python -m ai.exam --net a.onnx b.pt     (cekirdek + ag; .pt once onnx'e cevrilir)    --quick: 4 sahne
Kayitlar .nvg-ai/ham ve .nvg-ai/gece; 019 yok (cekilirken isik degismis).
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import takewhile
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np

from nvg import core as C
from nvg import memory as M
from nvg import pipeline as pl
from nvg import raw, track

try:
    from nvg import fast
    FAST = fast.load()                       # C surumu ayni sonucu ~30 kat hizli verir
except Exception:
    FAST = None
for _k in filter(None, os.environ.get("NVG_CORE", "").split(",")):   # ayar taramasi: NVG_CORE="SLOPE=.3,LEVEL=0"
    setattr(C, _k.split("=")[0], float(_k.split("=")[1]))
HOME, ROOT = Path.home() / ".nvg-ai", Path(__file__).resolve().parents[1]
SCENES = ("gece", "017", "018", "002", "005", "006", "007", "010", "014")
QUICK = ("gece", "002", "006", "017")
REPLAY = ("002", "003", "005", "006", "017", "018", "019", "k8", "k32", "k128")
DEG = 240 / 43.0
READOUT = .018                              # IMX477 2028x1520: ortadaki 1440 satirin okunma suresi (sn)
CASES = {"durus": (0, 1), "5": (5, 1), "15": (15, 1), "yuruyus": ("walk", 1), "ani": ("glance", 1), "durus/4": (0, .25), "5/4": (5, .25), "15/4": (15, .25)}
BASE = "294K cihaz"
LIGHTS = ("8 kat sonus", "3 kat artis", "lamba yandi", "lamba sondu")
KEEP = HOME / "runs/sinav_temel_7.json"     # degismeyen 294K sonuclari; kare ya da olcut degisirse numarayi artir
MASK = pl.circle_mask()
MASK[:26] = MASK[-26:] = MASK[:, :26] = MASK[:, -26:] = False
_Y, _X = np.mgrid[:240, :240].astype(np.float32) - 119.5


# ---- sahne ve hareket
def scene(name):
    """(ortalama DN, birim gurultu kareleri)"""
    if name == "gece":
        r = np.load(HOME / "gece" / "001.npz")["R"].astype(np.float32) / 36 - raw.DARK
    else:
        p = np.load(HOME / "ham" / name / "gece66.npz")["planes"]
        r = np.stack([raw.planes_to_sums(x) for x in p]).astype(np.float32) / 36 - raw.DARK
    m = r[120:].mean(axis=0)
    n = r[:120] - m
    n -= pl.big_blur(np.float32(n.mean(axis=0)), 31)                 # kayit sirasinda isigin yavas degismesi gurultu degil
    k, q = C.noise()
    u = np.float32(np.clip(n / np.sqrt(k * np.maximum(m, 0) + q * q), -8, 8))
    # isigi cekim sirasinda degisen yerde (pencere, lamba) fark gurultu degildir; sahne kayarken ekrana yapisik
    # leke gibi kalirdi (014'te piksellerin %6.5'i). Oralara olagan gurultu konur
    sd = u.std(axis=0)
    lag = (u[1:] * u[:-1]).mean(axis=0) / np.maximum(sd ** 2, .01)
    bad = pl.box_blur(np.float32((np.abs(u.mean(axis=0)) > .45) | (sd > 1.4) | (sd < .7) | (lag > .45)), 3) > .2
    u[:, bad] = np.random.default_rng(0).standard_normal((len(u), int(bad.sum())), dtype=np.float32)
    return m, u


def path(t, kind):
    """kameranin konumu: (y, x, yatma, olcek)"""
    s = lambda a, f, p: a * np.sin(2 * np.pi * f * t + p)            # noqa: E731
    y, x = s(1.3, .31, .4) + s(.45, .93, 2) + s(.10, 8.3, 1), s(1.6, .27, 1.1) + s(.5, 1.1, .3) + s(.12, 7.1, 2)
    th, zm = s(.008, .23, 1), 0.0
    if kind == "walk":
        y, x, th, zm = y + s(4, 1.9, 0), x + s(3, .95, .5), th + s(.015, .95, 1.5), .012 * t
    elif kind == "glance":                                           # 1.5-1.9 sn: 32 derece ani donus, sonra dur
        u = min(max((t - 1.5) / .4, 0.0), 1.0)
        u = u * u * (3 - 2 * u)
        y, x, th = y + 27 * u, x + 178 * u, th + .03 * u
    elif kind:
        w = kind * DEG / 110.0
        u = w * max(0.0, t - 1.2)
        y, x, th = y + 20 * np.sin(.7 * u), x + 110 * np.sin(u), th + .025 * np.sin(.8 * u)
    return y, x, th, zm


def camera(t, kind):
    """t anindaki konum; satirlar ~18 ms'de sirayla okundugu icin hizla orantili egilme dahil"""
    a, b = path(t - READOUT / 2, kind), path(t + READOUT / 2, kind)
    y, x, th, zm = path(t, kind)
    return track.pose6(y, x, th, zm, (b[0] - a[0]) / 240, (b[1] - a[1]) / 240)


def view(big, pose):
    y, x, *lin = pose
    iy, ix = int(np.floor(y)), int(np.floor(x))
    a = big[348 + iy:612 + iy, 348 + ix:612 + ix]
    if FAST is None:
        return track.resample(a, y - iy, x - ix, *lin)[12:252, 12:252]
    o = np.empty((264, 264), np.float32)
    FAST.nvg_resample_wide(np.ascontiguousarray(a, np.float32), o, np.float32([y - iy, x - ix, *lin]))
    return o[12:252, 12:252].copy()


def frames(mean, unit, case, sec=3.8):
    """(kare, keskin referans, pozlama telafisi, zaman)"""
    kind, dim = CASES[case]
    fast = isinstance(kind, str) or kind >= 11
    fps, exp, c = (20, .033, 2.0) if fast else (15, .066, 1.0)
    big = np.float32(np.pad(mean, 360, mode="reflect") * dim)
    k, q = C.noise(scale=c)
    for i in range(int(sec * fps)):
        t = i / fps
        blur = sum(view(big, camera(t + exp * u, kind)) for u in (.1, .3, .5, .7, .9)) / 5
        yield (np.float32(blur + unit[(i * 7) % len(unit)] * np.sqrt(k * np.maximum(blur, 0) + q * q)),
               view(big, camera(t + exp / 2, kind)), c, t)


# ---- olcut
def hp(a):
    return a - pl.big_blur(np.float32(a), 31)


def dark_mask(ref):
    """gorunen alanin karanlik %80'i, parlak yerlerin cevresi haric"""
    hi = ref > np.percentile(ref[MASK], 80)
    return MASK & ~hi & (pl.box_blur(np.float32(hi & (ref > 40)), 17) < 1e-6)


def score(out, ref, m):
    """ince ayrintida sinyal/gurultu gucu, ekrandaki tonla. Gozun gormeyecegi kucuk kayma, donme, egilme ve
    olcek farki (<~0.5 px) cezalandirilmaz: referansin egimleri de aciklayici olarak girer"""
    o, r = raw.tone(np.float32(out)), raw.tone(np.float32(ref))
    gy, gx = np.gradient(r)
    A = np.stack([hp(v)[m] for v in (r, gx, gy, gy * _X, gy * _Y, gx * _X, gx * _Y)], 1).astype(np.float64)
    b = hp(o)[m].astype(np.float64)
    A, b = A - A.mean(axis=0), b - b.mean()
    k = np.linalg.lstsq(A, b, rcond=None)[0]
    return 0.0 if k[0] <= 0 else float(((A @ k) ** 2).sum() / max(((b - A @ k) ** 2).sum(), 1e-12))


# ---- modeller: ad -> yeni bir step(s, c) ureten fonksiyon
_S = {}


def _session(p):
    if p not in _S:
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = o.inter_op_num_threads = 1
        s = ort.InferenceSession(str(p), o, providers=["CPUExecutionProvider"])
        n = s.get_inputs()[0].name
        _S[p] = lambda x: s.run(None, {n: x})[0]
    return _S[p]


def late(d):
    """nvg.memory.Worker'in en iyi hali: sonuc bir kare geriden, o anki konuma kaydirilmis"""
    back, front, st = M.Tracker(), M.Tracker(), [None]

    def step(s, c):
        s = pl.row_fix(np.float32(s))
        out = s
        if st[0] is not None:
            ref, clean, k = st[0]
            ref = ref if k == c else np.float32(M.vst(clean, c))
            sh = front.find(ref, np.float32(M.vst(s, c)))
            out = pl.box_blur(s, 3) if sh is None else pl.shift_fill(clean, *sh, s)
        clean = np.float32(d.step(s, M._track(back, d, s, c), c))
        st[0] = np.float32(M.vst(clean, c)), clean, c
        return np.float32(out)
    return step


def make(name, still=False):
    """still: izleyici kapali (duz zeminde yalniz suzgec sinanir)"""
    if name == BASE:
        d = M.MemoryDenoiser(_session(ROOT / "models/nvg_hafiza_294.onnx"))
        if still:                                                    # gecikmesi goruntuyu kaydirir, suzgeci bozmaz
            return lambda s, c: np.float32(d.step(pl.row_fix(np.float32(s)), (0, 0), c))
        return late(d)
    net = None if name.startswith("cekirdek") else _session(Path(name))
    table = C.load_table(ROOT / "models/nvg_tablo.npz")
    if FAST is not None:
        core, fix = fast.FastCore(table, net), fast.row_fix
    else:
        from nvg.net import Net
        core, fix = C.Core(table, net and Net(net)), pl.row_fix
    if still:
        core.tracker.find = lambda *_: track.STILL
    return lambda s, c: core.step(fix(np.float32(s)), *C.noise(scale=c), .99 if c == 1 else .66)


# ---- gorevler
def run_clean(a):
    name, case, models = a
    fr = list(frames(*scene(name), case, 2.5 if case == "ani" else 3.8))     # ani: durduktan sonraki ilk 0.6 sn puanlanir
    out = {}
    for m in models:
        step, got = make(m), []
        for s, ref, c, t in fr:
            o = step(s, c)
            if t > (1.9 if case == "ani" else 2):
                d = dark_mask(ref)
                got.append((score(o, ref, d) if d.sum() > 2000 else np.nan, score(o, ref, MASK)))
        out[m] = np.nanmedian(np.array(got), axis=0).tolist()
    return "clean", name, case, out


def _pair(model, bg, draw, n, keep, still=True, unit=None):
    """ayni gurultuyle hedefli/hedefsiz iki gecis; keep(i, fark) olcer"""
    k, q = C.noise()
    a, b = make(model, still), make(model, still)
    sd = np.sqrt(k * bg + q * q)
    for i in range(n):
        x = np.float32(bg + unit[i % 120] * sd)
        keep(i, a(x + draw(i), 1.0) - b(x, 1.0))


def run_targets(a):
    model, bg, unit = a
    k, q = C.noise()
    sd = float(np.sqrt(k * bg + q * q))
    out, xs = {}, (30, 75, 120, 165)
    for v in (.5, 1, 2):                                             # uzakta yuruyen insan: 4x9 piksel
        lev, got = (1.5 * sd, 3 * sd), [[], []]

        def boxes(i):
            return [[(y, int(round(x + v * max(0, i - 10)))) for x in xs] for y in (70, 150)]

        def draw(i):
            p = np.zeros((240, 240), np.float32)
            for L, row in zip(lev, boxes(i)):
                for y, x in row:
                    p[y:y + 9, x:x + 4] = L
            return p

        def keep(i, d):
            if i >= 24:
                for g, L, row in zip(got, lev, boxes(i)):
                    g.append(np.mean([d[y:y + 9, x:x + 4].mean() for y, x in row]) / L)
        _pair(model, bg, draw, 46, keep, unit=unit)
        out[f"yuruyen {v}"] = [float(np.mean(g)) for g in got]
    lev, ys, G = [m * sd for m in (1, 1.5, 2.5, 5)], (30, 75, 120, 165), []

    def draw2(i):                                                    # 20-49: gelip duran insan, sonra gider
        p = np.zeros((240, 240), np.float32)
        if 20 <= i < 50:
            for y, L in zip(ys, lev):
                for x in (45, 85, 125, 165):
                    p[y:y + 20, x:x + 8] = L
        return p

    def keep2(i, d):
        G.append([np.mean([d[y + 1:y + 19, x + 1:x + 7].mean() for x in (45, 85, 125, 165)]) / L for y, L in zip(ys, lev)])
    _pair(model, bg, draw2, 70, keep2, unit=unit)
    G = np.array(G)
    out["duran 1 sn"], out["hayalet 1 sn"] = G[34:37].mean(axis=0).tolist(), G[64:67].mean(axis=0).tolist()
    if bg == 3:
        f = make(model, True)
        for i in range(40):
            o = f(np.float32(3 + unit[i] * sd), 1.0)
        out["leke"] = float(pl.box_blur(hp(o), 7)[MASK].std())
    return "target", model, bg, out


def run_walker(a):
    """gercek sahne, dogal salinim, izleyici acik: 5x14 piksellik insan yuruyor (2.5 gurultu). Ne kadari ekranda?"""
    name, model, gain = a
    mean, unit = scene(name)
    big = np.float32(np.pad(mean * gain, 360, mode="reflect"))
    k, q = C.noise()
    on, off, got = make(model), make(model), []
    for i in range(54):
        pose = camera(i / 15, 0)
        s = view(big, pose)
        sd = np.sqrt(k * np.maximum(s, 0) + q * q)
        p = np.zeros((240, 240), np.float32)
        spots = [(y, int(round(x + (1.2 * (i - 16) if i > 16 else 0)))) for y in (70, 150) for x in (50, 100, 150)]
        for y, x in spots:
            p[y:y + 14, x:x + 5] = 2.5
        p *= sd
        n = unit[(i * 7) % 120] * sd
        d = on(s + p + n, 1.0) - off(s + n, 1.0)
        if i > 26:
            got.append(float(d[p > 0].sum() / p[p > 0].sum()))
    return "walker", f"{name}x{gain}", model, float(np.median(got))


def run_close(a):
    """onunden, sahneden 3 kat parlak ve dokulu biri geciyor (96 piksel, karede 4): arka planin puani, ayni kareler
    kimse yokken alinan puana oran. Izleyici kisiyi izlerse arka plan bulanir (22 Ara 2026'ya kadar oyleydi: 0.1-0.3)"""
    name, model = a
    mean, unit = scene(name)
    big, cloth = np.float32(np.pad(mean, 360, mode="reflect")), scene("002")[0]
    cloth = np.pad(cloth / np.median(cloth[60:180, 60:180]), 200, mode="reflect") * float(np.median(mean)) * 3
    (k, q), wide, got = C.noise(), 96, []
    on, off, x = make(model), make(model), np.arange(240)
    for i in range(64):
        t, left = i / 15, 4 * (i - 20) - 96
        s = sum(view(big, camera(t + .066 * u, 0)) for u in (.1, .5, .9)) / 3
        p, at = s.copy(), (x >= left) & (x < left + wide)
        p[40:, at] = cloth[240:440, 260 + x[at] - left]
        n = unit[(i * 7) % 120]
        o, z = (f(np.float32(v + n * np.sqrt(k * np.maximum(v, 0) + q * q)), 1.0) for f, v in ((on, p), (off, s)))
        if i > 28:
            ref, m = view(big, camera(t + .033, 0)), MASK & (np.abs(x - left - wide / 2) > wide / 2 + 12)
            got.append((score(o, ref, m), score(z, ref, m)))
    u, v = np.median(np.array(got), axis=0)
    return "close", name, model, float(u / v)


def run_light(a):
    """ani isik: 30. karede isik degisir (pozlama ayni kalir; otomatik pozlama ~0.5 sn sonra yetisir). Ilk karenin ve 5.
    karenin puani / hep o isikta olsaydi alacagi puan"""
    name, kind, models = a
    mean, unit = scene(name)
    y, x = np.mgrid[:960, :960].astype(np.float32)
    pool = 1 + 9 * np.exp(-((y - 440) ** 2 + (x - 560) ** 2) / (2 * 90 ** 2))
    dim = kind.endswith(("sonus", "sondu"))
    old = np.float32(np.pad(mean, 360, mode="reflect") * (4 if dim else 1))
    new = np.float32(np.minimum(old * {"8 kat sonus": 1 / 8, "3 kat artis": 3, "lamba yandi": pool, "lamba sondu": 1 / pool}[kind], 3838))
    (k, q), out = C.noise(), {}
    noisy = lambda s, i: np.float32(np.minimum(s + unit[(i * 7) % 120] * np.sqrt(k * np.maximum(s, 0) + q * q), 3838))    # noqa: E731
    for m in models:
        f, g, got = make(m), make(m), []
        for i in range(35):
            pose = camera(i / 15, 0)
            ref = view(new, pose)
            o, z = f(noisy(ref if i >= 30 else view(old, pose), i), 1.0), g(noisy(ref, i), 1.0)
            if i in (30, 34):
                got.append(score(o, ref, MASK) / max(score(z, ref, MASK), 1e-6))
        out[m] = got
    return "light", kind, name, out


def run_track(a):
    """izleyicinin hafizaya gore kayma hatasi (piksel): ortanca, %95. Kamera hareketi bilindigi icin dogrudan olculur"""
    name, case = a
    kind, _ = CASES[case]
    core = (fast.FastCore if FAST is not None else C.Core)(C.load_table(ROOT / "models/nvg_tablo.npz"))
    at, slow, prev, err = np.zeros(2), np.zeros(2), None, []
    for s, _, c, t in frames(*scene(name), case, 3.0):
        core.step((fast.row_fix if FAST is not None else pl.row_fix)(np.float32(s)), *C.noise(scale=c), .99 if c == 1 else .66)
        p = np.array(path(t + (.033 if c == 1 else .0165), kind)[:2])
        if prev is not None:
            at = at + core.tracker.vel + p - prev
            err.append(np.hypot(*(at - slow)))
            slow = slow + .1 * (at - slow)
        prev = p
    return "track", case, name, [float(v) for v in np.percentile(err[3:], (50, 95))]


def to_onnx(p):
    """egitim ciktisi (.pt) -> yanina ayni adla .onnx"""
    if not str(p).endswith(".pt"):
        return p
    from ai import core_model as T
    net, ck = T.load(p)
    q = str(Path(p).with_name(f"{Path(p).parent.name}_{ck['step']}.onnx"))
    T.export(net, q)
    return q


def run_replay(a):
    """gercek kayit, gercek kare sirasi, benzetim yok (kamera sabit). Son kareler / uzun ortalama puani ve ekran titremesi"""
    name, models = a
    f = HOME / "ham" / ("011" if name[0] == "k" else name) / (f"{name}.npz" if name[0] == "k" else "gece66.npz")
    load = lambda p: np.stack([raw.planes_to_sums(x) for x in np.load(p)["planes"]]).astype(np.float32) / 36 - raw.DARK    # noqa: E731
    x = load(f)
    ref = x.mean(axis=0)
    if name[0] == "k":                                               # ayni sahnenin aydinlik, temiz cekimi
        r = load(f.with_name("ref.npz")).mean(axis=0)
        ref = np.float32(r * np.median(ref) / np.median(r))
    out = {}
    for m in models:
        step, s, z = make(m), [], []
        for i, v in enumerate(x):
            o = step(v, 1.0)
            if i >= 45:
                z.append(np.log1p(np.maximum(o, 0) / 2))
                if i % 10 == 5:
                    s.append(score(o, ref, MASK))
        out[m] = [float(np.median(s)), float(np.diff(np.stack(z), axis=0)[:, MASK].std()) * 100]
    return "replay", name, None, out


def main():
    args = sys.argv[1:]
    quick = "--quick" in args
    nets = list(takewhile(lambda a: not a.startswith("--"), args[args.index("--net") + 1:])) if "--net" in args else []
    models = [BASE, "cekirdek", *[to_onnx(n) for n in nets]]
    sc = QUICK if quick else SCENES
    unit = scene("017")[1]
    t, res = time.time(), {"clean": {}, "target": {}, "walker": {}, "close": {}, "light": {}, "replay": {}, "track": {}}
    kept = json.loads(KEEP.read_text(encoding="utf-8")) if KEEP.exists() else {}
    run = models if not kept else models[1:]
    jobs = [(run_clean, (s, c, run)) for s in (sc if kept else SCENES) for c in CASES]
    jobs += [(run_targets, (m, bg, unit)) for m in run for bg in (3, 30, 100)]
    jobs += [(run_walker, (s, m, g)) for m in run for s, g in (("006", 1), ("018", 1), ("018", 5))]
    jobs += [(run_close, (s, m)) for m in run for s in ("006", "017", "018")]
    jobs += [(run_replay, (s, run)) for s in REPLAY]
    jobs += [(run_light, (s, k, run)) for s in ("gece", "006", "007", "017", "018") for k in LIGHTS]
    jobs += [(run_track, (s, c)) for s in ("gece", "006", "010", "014", "017", "018") for c in ("durus", "15", "yuruyus", "ani", "15/4")]
    with ProcessPoolExecutor(min(16, max(2, (os.cpu_count() or 4) - 6))) as ex:
        for f in [ex.submit(*j) for j in jobs]:
            kind, a, b, v = f.result()
            if kind == "replay":
                res[kind][a] = v
            else:
                res[kind].setdefault(a, {})[b] = v
    if not kept:
        kept = {"clean": {s: {c: v[BASE] for c, v in d.items()} for s, d in res["clean"].items()},
                "target": {str(b): v for b, v in res["target"][BASE].items()}, "walker": {s: d[BASE] for s, d in res["walker"].items()},
                "close": {s: d[BASE] for s, d in res["close"].items()},
                "light": {k: {s: v[BASE] for s, v in d.items()} for k, d in res["light"].items()},
                "replay": {s: d[BASE] for s, d in res["replay"].items()}}
        KEEP.write_text(json.dumps(kept), encoding="utf-8")
    for s in sc:
        for c in CASES:
            res["clean"][s][c][BASE] = kept["clean"][s][c]
    res["target"][BASE] = {int(b): v for b, v in kept["target"].items()}
    for k in ("walker", "close", "replay"):
        for s, v in kept[k].items():
            res[k][s][BASE] = v
    for k, d in kept["light"].items():
        for s, v in d.items():
            res["light"][k][s][BASE] = v
    report(res, models, sc)
    if "--json" in args:
        Path(args[args.index("--json") + 1]).write_text(json.dumps(res), encoding="utf-8")
    print(f"{time.time() - t:.0f} sn")


def report(res, models, sc):
    short = {m: (m if len(m) < 14 else Path(m).parent.name + "/" + Path(m).stem)[-24:] for m in models}
    for k, ad in ((0, "karanlik bolge"), (1, "tum goruntu")):
        print(f"\n{ad}: ince ayrinti gucu, Pi'deki 294K'ya oran (geometrik ort. / kazanilan sahne)")
        print(" " * 24 + "".join(f"{c:>11}" for c in CASES))
        for m in models:
            row = []
            for c in CASES:
                # 1'in altindaki puan "gorulecek ayrinti yok" demek: sifira yakin iki sayinin orani ortalamayi bozmasin
                # (22 Ara 2026: 010 dururken 0.35/0.02 = 17 kat, ortalamayi 1.4 kat sisiriyordu)
                r = [max(res["clean"][s][c][m][k], 1.0) / max(res["clean"][s][c][BASE][k], 1.0) for s in sc]
                r = [x for x in r if np.isfinite(x)]
                row.append(f"{np.exp(np.mean(np.log(r))):.2f} /{sum(x > 1.02 for x in r)}")
            print(f"{short[m]:24}" + "".join(f"{x:>11}" for x in row))
    print("\nekranda kalan kontrast (1 = tam)" + " " * 4 + "yuruyen 4x9, 1.5|3 gurultu: 0.5 / 1 / 2 px/kare" + " " * 6 + "duran 1 sn (1|1.5|2.5|5)   hayalet 1 sn")
    for m in models:
        for bg in (3, 30, 100):
            r = res["target"][m][bg]
            print(f"{short[m]:24} {bg:>3} DN  " + "  ".join("%.2f|%.2f" % tuple(r[f"yuruyen {v}"]) for v in (.5, 1, 2)) + "     " +
                  "|".join(f"{x:.2f}" for x in r["duran 1 sn"]) + "   " + "|".join(f"{x:.2f}" for x in r["hayalet 1 sn"]) + (f"   leke {r['leke']:.3f} DN" if bg == 3 else ""))
    print("\ngercek sahnede yuruyen insan (izleyici acik, 2.5 gurultu): " + " | ".join(f"{short[m]} " + " ".join(f"{s}:{res['walker'][s][m]:.2f}" for s in res["walker"]) for m in models))
    print("yakindan biri gecerken arka plan (1 = kimse yokmus gibi): " + " | ".join(f"{short[m]} " + " ".join(f"{s}:{res['close'][s][m]:.2f}" for s in res["close"]) for m in models))
    print("\nani isik: 1. ve 5. karenin puani, hep o isikta olsaydi alacagina oran")
    for m in models:
        print(f"{short[m]:24}" + "".join("  %s %.2f %.2f" % (k, *np.exp(np.mean([np.log(np.maximum(v[m], 1e-3)) for v in res["light"][k].values()], axis=0))) for k in LIGHTS))
    print("\nizleyicinin hatasi, piksel (ortanca / %95; cekirdek)\n" + " " * 8 + "".join(f"{s:>12}" for s in next(iter(res["track"].values()))))
    for c, d in res["track"].items():
        print(f"{c:8}" + "".join("%7.2f/%4.2f" % tuple(v) for v in d.values()))
    print("\ngercek kayit oynatma (benzetim yok, kamera sabit): puan / ekran titremesi (log %)")
    print(" " * 24 + "".join(f"{s:>12}" for s in REPLAY))
    for m in models:
        print(f"{short[m]:24}" + "".join("%7.0f/%-4.1f" % tuple(res["replay"][s][m]) for s in REPLAY))


if __name__ == "__main__":
    main()
