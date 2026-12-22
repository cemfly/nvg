"""Olcum: gercek kamera ve ekranla calisirken kare hizi, gecikme, kare kaybi, asama sureleri, islemci, bellek, isi.

  python3 nvg_v03.py --set measure=60 ...      60 sn olcer, ~/nvg_olcum/<no>/ altina yazar ve cikar
  tools/pi_06.ps1 -Adim olcum                  ayni is PC'den, sonuclar PC'ye iner

ozet.txt insan icin, ozet.json karsilastirma icin, kareler.csv kare basina, sistem.csv saniyede bir.
Gecikme: kameranin zaman damgasindan (kare okunmaya baslarken) o karenin son pikseli ekrana yazilana kadar. Pozlamanin
kendisi (ortalama yarisi) ve panelin tazelemesi bunun disindadir; ikisi de yazilimla olculemez.
"""
import csv
import json
import os
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from nvg.recorder import make_session_dir

WARM = 5.0                     # sn: acilista otomatik pozlama ve hafiza yerlesirken olculenler sayilmaz
STAGES = (("bekleme", "bekle", "alindi"), ("ham toplama", "alindi", "hazir"), ("isleme", "hazir", "islendi"),
          ("renk + yazi", "islendi", "verildi"), ("ekran sirasi", "verildi", "yazma0"), ("SPI", "yazma0", "yazma1"))
COLS = ("no", "sensor", "sure_ms", "poz_ms", "kazanc", "bekle", "alindi", "hazir", "islendi", "verildi", "yazma0", "yazma1",
        "ag", "ag_ms", "kayip", "hiz", "isik")


def _read(path, default=""):
    try:
        return Path(path).read_text()
    except OSError:
        return default


def system():
    """anlik sistem durumu; okunamayan deger NaN"""
    nan, mem = float("nan"), {}
    for line in _read("/proc/meminfo").splitlines():
        k, _, v = line.partition(":")
        mem[k] = float(v.split()[0]) / 1024 if v.split() else nan
    rss = [line.split()[1] for line in _read("/proc/self/status").splitlines() if line.startswith("VmRSS")]
    cpu = [float(v) for v in _read("/proc/stat", "cpu").splitlines()[0].split()[1:9]]
    one = lambda p, q: float(_read(p, "nan") or "nan") / q                                       # noqa: E731
    return {"mesgul": sum(cpu) - sum(cpu[3:5]) if cpu else nan, "toplam": sum(cpu) if cpu else nan,
            "surec": time.process_time(), "bellek_mb": float(rss[0]) / 1024 if rss else nan,
            "bos_mb": mem.get("MemAvailable", nan), "isi": one("/sys/class/thermal/thermal_zone0/temp", 1000),
            "mhz": one("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", 1000)}


def throttled():
    """vcgencmd get_throttled: 0 temiz. Bit 0/16 dusuk voltaj, 1/17 frekans siniri, 2/18 kisma, 3/19 isi siniri (16+: acilistan beri)"""
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2).stdout
        return int(out.strip().split("=")[1], 16)
    except Exception:
        return None


def boot_offset():
    """SensorTimestamp CLOCK_BOOTTIME'dir, time.monotonic CLOCK_MONOTONIC: Pi uyumadikca ayni"""
    if not hasattr(time, "CLOCK_BOOTTIME"):
        return 0.0
    return time.clock_gettime(time.CLOCK_BOOTTIME) - time.monotonic()


def stats(v):
    """ortalama, %50, %95, %99, en buyuk (ms)"""
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)] * 1000
    if not len(v):
        return None
    return {"ort": float(v.mean()), "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)),
            "p99": float(np.percentile(v, 99)), "en_cok": float(v.max())}


def summary(rows, sysrows, start, replaced=0):
    """rows: (n, len(COLS)) dizi, zamanlar monotonic sn; sysrows: [(t, system()), ...]; start: sayimin basladigi an.
    Doner: json'a yazilabilir sozluk"""
    a = {c: rows[:, i] for i, c in enumerate(COLS)}
    keep = a["alindi"] >= start
    a = {c: v[keep] for c, v in a.items()}
    n = len(a["no"])
    if n < 3:
        return {"kare": n, "hata": "olculecek kadar kare gelmedi"}
    dt = np.diff(a["sensor"])
    want = a["sure_ms"][1:] / 1000
    want = np.where((want > 0) & np.isfinite(want), want, np.median(dt))
    lost = np.maximum(np.rint(dt / want) - 1, 0)                                 # sensorun verdigi, bizim gormedigimiz kareler
    shown = np.isfinite(a["yazma1"])
    span = a["alindi"][-1] - a["alindi"][0]
    out = {"kare": n, "sure_sn": float(span),
           "sensor_fps": float((n - 1 + lost.sum()) / (a["sensor"][-1] - a["sensor"][0])), "islenen_fps": float((n - 1) / span),
           "ekran_fps": float(max(shown.sum() - 1, 0) / max(np.ptp(a["yazma1"][shown]), 1e-9)) if shown.sum() > 1 else 0.0,
           "kacan_kare": int(lost.sum()), "kacan_yuzde": float(100 * lost.sum() / (n + lost.sum())),
           "ekranda_atlanan": int(n - shown.sum()), "ekranda_atlanan_yuzde": float(100 * (n - shown.sum()) / n), "ustune_yazilan": int(replaced),
           "gecikme": stats((a["yazma1"] - a["sensor"])[shown]), "kare_araligi": stats(np.diff(a["yazma1"][shown])) if shown.sum() > 2 else None,
           "asama": {name: stats(a[t1] - a[t0]) for name, t0, t1 in STAGES},
           "ag": {"acik_yuzde": float(100 * np.mean(a["ag"] > 0)), "ms": stats(a["ag_ms"][a["ag"] > 0] / 1000)},
           "izleyici_kayip_yuzde": float(100 * np.mean(a["kayip"] > 0)),
           "pozlama_ms": float(np.median(a["poz_ms"])), "kazanc": float(np.median(a["kazanc"])), "isik_dn": float(np.median(a["isik"]))}
    q = max(n // 4, 2)                                                            # uzun kosuda yavaslama var mi
    out["fps_ilk_ceyrek"] = float((q - 1) / max(a["alindi"][q - 1] - a["alindi"][0], 1e-9))
    out["fps_son_ceyrek"] = float((q - 1) / max(a["alindi"][-1] - a["alindi"][-q], 1e-9))
    s = [(t, d) for t, d in sysrows if t >= start]
    if len(s) > 1:
        g = {k: np.array([d[k] for _, d in s], np.float64) for k in s[0][1]}
        t, hours = np.array([t for t, _ in s]), (s[-1][0] - s[0][0]) / 3600
        ok = np.isfinite(g["bellek_mb"])
        out["sistem"] = {
            "islemci_yuzde": float(100 * (g["mesgul"][-1] - g["mesgul"][0]) / max(g["toplam"][-1] - g["toplam"][0], 1e-9)),
            "surec_yuzde": float(100 * (g["surec"][-1] - g["surec"][0]) / (t[-1] - t[0])),
            "bellek_mb": float(np.nanmax(g["bellek_mb"])) if ok.any() else float("nan"), "bos_mb": float(np.nanmin(g["bos_mb"])) if np.isfinite(g["bos_mb"]).any() else float("nan"),
            "bellek_artisi_mb_saat": float(np.polyfit(t[ok] - t[0], g["bellek_mb"][ok], 1)[0] * 3600) if ok.sum() > 10 and hours > .05 else None,
            "isi_ilk": float(g["isi"][0]), "isi_en_cok": float(np.max(g["isi"])), "isi_son": float(g["isi"][-1]), "mhz_en_az": float(np.min(g["mhz"]))}
    return out


def text(s):
    """ozetin insan icin hali"""
    if "hata" in s:
        return f"OLCUM YAPILAMADI: {s['hata']} ({s['kare']} kare)"
    f = lambda d: "olculemedi" if d is None else f"ort {d['ort']:6.1f}   %50 {d['p50']:6.1f}   %95 {d['p95']:6.1f}   %99 {d['p99']:6.1f}   en cok {d['en_cok']:6.1f} ms"      # noqa: E731
    out = [f"{s['kare']} kare, {s['sure_sn']:.0f} sn   (pozlama {s['pozlama_ms']:.0f} ms, kazanc {s['kazanc']:.1f}x, sahne {s['isik_dn']:.1f} DN)",
           f"kare hizi: sensor {s['sensor_fps']:.2f}   islenen {s['islenen_fps']:.2f}   ekran {s['ekran_fps']:.2f} FPS",
           f"kayip: kameradan alinamayan {s['kacan_kare']} (%{s['kacan_yuzde']:.1f}), ekrana yetismeyen {s['ekranda_atlanan']} (%{s['ekranda_atlanan_yuzde']:.1f})",
           f"gecikme (sensor -> ekran)  {f(s['gecikme'])}", f"ekranda kare araligi       {f(s['kare_araligi'])}"]
    out += [f"  {name:24} {f(v)}" for name, v in s["asama"].items()]
    if s["ag"]["acik_yuzde"]:
        out.append(f"  ag (islemenin icinde)    {f(s['ag']['ms'])}   karelerin %{s['ag']['acik_yuzde']:.0f}'inde")
    out.append(f"izleyici emin olamadi: karelerin %{s['izleyici_kayip_yuzde']:.1f}'i")
    out.append(f"ilk ceyrek {s['fps_ilk_ceyrek']:.2f} FPS, son ceyrek {s['fps_son_ceyrek']:.2f} FPS")
    q = s.get("sistem")
    if q:
        leak = q["bellek_artisi_mb_saat"]
        out.append(f"islemci: butun kart %{q['islemci_yuzde']:.0f}, program %{q['surec_yuzde']:.0f} (tek cekirdek = %100), en dusuk hiz {q['mhz_en_az']:.0f} MHz")
        out.append(f"bellek: program en cok {q['bellek_mb']:.0f} MB, kartta en az {q['bos_mb']:.0f} MB bos" + ("" if leak is None else f", artis {leak:+.1f} MB/saat"))
        out.append(f"isi: {q['isi_ilk']:.0f} -> {q['isi_son']:.0f} C, en cok {q['isi_en_cok']:.0f} C")
    if s.get("kisma") is not None:
        bits = s["kisma"]
        why = [t for b, t in ((0, "SU AN DUSUK VOLTAJ"), (1, "frekans sinirli"), (2, "su an kisiliyor"), (3, "isi siniri"), (16, "dusuk voltaj oldu"),
                              (17, "frekans sinirlandi"), (18, "kisildi"), (19, "isi sinirina geldi")) if bits >> b & 1]
        out.append("besleme ve isi: temiz (get_throttled 0x0)" if not bits else f"BESLEME/ISI SORUNU 0x{bits:x}: {', '.join(why)}. Sureler guvenilmez")
    return "\n".join(out)


class Meter:
    """ana dongu her karede frame(), ekran is parcacigi her yazista shown() cagirir; sure dolunca over() dogru olur,
    finish() dosyalari yazar. Yer bastan ayrilir: olcumun kendisi bellek artisi gibi gorunmesin"""

    def __init__(self, seconds, base, info=None, clock=time.monotonic, every=1.0, fps=45):
        self.dir, self.seconds, self.clock, self.info = make_session_dir(base), float(seconds), clock, dict(info or {})
        self.rows = np.full((int((self.seconds + WARM) * fps) + 100, len(COLS)), np.nan)          # satir = kare numarasi
        self.sys, self.offset = deque(maxlen=100_000), boot_offset()
        self.start = clock() + min(WARM, self.seconds / 4)
        self.end = self.start + self.seconds
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, args=(every,), daemon=True, name="olcum")
        self._thread.start()

    def _watch(self, every):
        while not self._stop.wait(every):
            self.sys.append((self.clock(), system()))

    def over(self):
        return self.clock() >= self.end

    def frame(self, no, md, times, proc):
        """no: 0'dan baslayan kare numarasi; times: (bekle, alindi, hazir, islendi, verildi) monotonic sn;
        proc: nvg.engine.Engine ya da nvg.pipeline.Processor"""
        if no >= len(self.rows):
            return
        core = getattr(proc, "core", None)
        net = getattr(proc, "mode", "") == "net"
        self.rows[no, :10] = (no, md.get("SensorTimestamp", 0) / 1e9 - self.offset, md.get("FrameDuration", 0) / 1000,
                              md.get("ExposureTime", 0) / 1000, md.get("AnalogueGain", 0), *times)
        self.rows[no, 12:] = (net, getattr(proc, "net_ms", 0.0) if net else np.nan, core.tracker.lost if core is not None else 0,
                              core.speed if core is not None else np.nan, proc.tone.light if hasattr(proc, "tone") else np.nan)

    def shown(self, no, t0, t1):
        """ekran: no numarali karenin yazilmasi t0'da basladi, t1'de bitti"""
        if no < len(self.rows):
            self.rows[no, 10:12] = t0, t1

    def finish(self, replaced=0, log=print):
        """replaced: ekrana yazilamadan yerine yenisi gelen kare sayisi. Doner: ozet"""
        self._stop.set()
        self._thread.join(3)
        self.sys.append((self.clock(), system()))
        rows = self.rows[np.isfinite(self.rows[:, 0])]
        s = summary(rows, list(self.sys), self.start, replaced)
        s["kisma"], s["bilgi"], s["tarih"] = throttled(), self.info, time.strftime("%Y-%m-%d %H:%M")
        t = text(s)
        (self.dir / "ozet.json").write_text(json.dumps(s, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        (self.dir / "ozet.txt").write_text(f"{s['tarih']}  {self.info}\n{t}\n", encoding="utf-8")
        with open(self.dir / "kareler.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(COLS)
            w.writerows([[f"{v:.6g}" if c not in ("sensor", "bekle", "alindi", "hazir", "islendi", "verildi", "yazma0", "yazma1") else f"{v:.6f}" for c, v in zip(COLS, r)] for r in rows])
        if self.sys:
            with open(self.dir / "sistem.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(("t", *self.sys[0][1]))
                w.writerows([[f"{t:.3f}", *(f"{v:.6g}" for v in d.values())] for t, d in self.sys])
        log(f"=== OLCUM ({self.dir})\n{t}")
        return s


class Tape:
    """ham kareleri (DN) olduklari gibi bellege alir: ayni kayit sonra 0.5 ve 0.6'ya verilir (tools/kiyas.py). 30 sn ~70 MB"""

    def __init__(self, seconds, path, clock=time.monotonic):
        self.path, self.end, self.clock = Path(path), clock() + min(WARM, seconds) + seconds, clock
        self.start, self.kare, self.md = self.end - seconds, [], []

    def over(self):
        return self.clock() >= self.end

    def offer(self, dn, md):
        if self.start <= self.clock() < self.end:
            self.kare.append(np.float16(dn))
            self.md.append((md.get("SensorTimestamp", 0) / 1e9, md.get("ExposureTime", 0), md.get("AnalogueGain", 0), md.get("FrameDuration", 0)))

    def save(self):
        if not self.kare:
            return 0
        tmp = self.path.with_suffix(".yarim")
        with open(tmp, "wb") as f:
            np.savez(f, dn=np.stack(self.kare), md=np.array(self.md, np.float64))
        os.replace(tmp, self.path)
        return len(self.kare)
