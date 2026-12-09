"""Ayarlar: varsayilanlar burada; NVG_<AD> ortam degiskeni ya da --set ad=deger ile degisir.

Ornek:  NVG_AI=0 python3 nvg_v03.py          (YZ kapali)
        python3 nvg_v03.py --set spi_hz=62500000 --set record_sec=5
"""
import os
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # proje kok dizini (models/ burada)


@dataclass
class Config:
    # ekran (GC9A01, SPI0 CE0)
    spi_hz: int = 40_000_000       # Pi 4'te gercek ~35.7 MHz (26.6 ms/kare); 62.5 MHz 15.6 ms ama gozle dogrulanmadi
    pin_dc: int = 25
    pin_rst: int = 27
    pin_bl: int = 18
    brightness: float = 1.0        # arka isik 0.05-1.0; 1'den kucukse yazilim PWM'i (deneysel)
    boot_test: bool = False        # acilista 0.5 sn sonuk yesil kablolama testi
    rotate: int = 0                # 0, 90, 180, 270
    hflip: bool = False
    vflip: bool = False
    color: str = "green"           # "green" (P43 benzeri) ya da "white"
    gamma: float = 0.8
    # kamera / pozlama
    fps: int = 20                  # aydinlikta kare hizi (pozlama en fazla 1/fps)
    min_fps: int = 15              # karanlikta pozlama 1/min_fps'e uzar
    max_analog: float = 22.26      # IMX477 analog kazanc siniri
    camera_timeout: float = 2.0    # bu kadar saniye kare gelmezse kamera yeniden acilir
    # isleme
    auto_gain: bool = True
    max_gain: float = 16.0         # normal modda germe tavani
    row_fix: bool = True
    row_fix_gain: float = 3.0      # satir duzeltme bu germenin ustunde
    deep_dark: bool = True         # YZ yoksa klasik derin karanlik modu (yavas EMA + 3x3)
    deep_box: int = 3
    deep_max_gain: float = 64.0    # YZ ve derin modda germe tavani
    # YZ (varsayilan kapali: model guvenlik testlerini -kucuk hedef, uydurma- gecene kadar; ai/evaluate.py)
    ai: bool = False
    ai_on: float = 8.0             # sahne bundan fazla germe isterse YZ acilir
    ai_off: float = 6.0            # bunun altinda kapanir
    ai_threads: int = 3
    ai_max_ms: float = 90.0        # YZ adimi ortalamada bundan uzun surerse YZ kapanir
    ai_model: str = "models/nvg_denoise.onnx"
    ai_weights: str = "models/nvg_denoise.npz"
    # yan ozellikler
    preview: bool = True           # http://<pi-ip>:<preview_port>
    preview_port: int = 8000
    record_sec: float = 0.0        # >0: bu kadar saniyede bir ekran goruntusu + durum ~/nvg_kayit/
    status_every: int = 40         # durum satiri kac karede bir

    def path(self, p):
        """goreli yollari proje kokune gore cozer"""
        p = Path(p)
        return p if p.is_absolute() else ROOT / p

    @classmethod
    def load(cls, argv=None, env=None):
        env = os.environ if env is None else env
        cfg = cls()
        raw = {}
        if "NVG_KAYIT" in env:                     # eski crontab satiri (nvg_v02) ile uyum
            raw["record_sec"] = env["NVG_KAYIT"]
        for f in fields(cls):
            key = "NVG_" + f.name.upper()
            if key in env:
                raw[f.name] = env[key]
        args = list(argv or [])
        while args:
            a = args.pop(0)
            if a == "--set" and args:
                k, _, v = args.pop(0).partition("=")
                raw[k.strip()] = v.strip()
            elif a.startswith("--set="):
                k, _, v = a[6:].partition("=")
                raw[k.strip()] = v.strip()
            else:
                raise SystemExit(f"bilinmeyen arguman: {a}  (kullanim: --set ad=deger)")
        names = {f.name: f for f in fields(cls)}
        for k, v in raw.items():
            if k not in names:
                raise SystemExit(f"bilinmeyen ayar: {k}")
            setattr(cfg, k, _convert(v, names[k].type))
        if cfg.rotate not in (0, 90, 180, 270):
            raise SystemExit(f"rotate 0/90/180/270 olmali, verilen: {cfg.rotate}")
        cfg.brightness = min(1.0, max(0.05, cfg.brightness))
        return cfg


def _convert(value, typ):
    name = typ if isinstance(typ, str) else typ.__name__
    if name == "bool":
        return str(value).strip().lower() in ("1", "true", "evet", "yes", "on", "acik")
    if name == "int":
        return int(float(value))
    if name == "float":
        return float(value)
    return str(value)
