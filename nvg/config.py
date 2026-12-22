"""Ayarlar: varsayilanlar burada; NVG_<AD> ortam degiskeni ya da --set ad=deger ile degisir.

Ornek:  NVG_AI=0 python3 nvg_v03.py          (YZ kapali)
        python3 nvg_v03.py --set spi_hz=62500000 --set record_sec=5
"""
import os
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # proje kok dizini (models/ burada)
MAX_FPS = 40                                       # IMX477, 12 bit, tam aci. Ustu gorusu 28 dereceye daraltir: 1:1 bozulur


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
    fps: int = 20                  # aydinlikta kare hizi (pozlama en fazla 1/fps). 30 ve 40 deneysel, Pi'de olculmedi:
                                   # 40 icin SPI'nin de yetismesi gerekir (spi_hz, once tools/pi_06.ps1 -Adim spi)
    min_fps: int = 15              # karanlikta pozlama 1/min_fps'e uzar
    max_analog: float = 22.26      # IMX477 analog kazanc siniri
    raw: bool = False              # sensorun 12 bit ham verisi (nvg/raw.py); olmazsa ISP karesine doner
    camera_timeout: float = 2.0    # bu kadar saniye kare gelmezse kamera yeniden acilir
    # isleme
    auto_gain: bool = True
    max_gain: float = 16.0         # normal modda germe tavani
    align: bool = True             # bas hareketinde ortalamalari faz korelasyonuyla yeni kareye hizala
    align_max: int = 60            # bundan buyuk kayma guvenilmez sayilir (hizalanmaz)
    motion: bool = True            # bas donerken kisa pozlama (yalniz ham veride) ve YZ'siz hizli mod
    motion_ms: int = 33            # hareketliyken en uzun pozlama; bulanikligi yariya indirir. En cok 1/fps
    motion_on: float = 60.0        # px/sn (~11 derece/sn) ustu hareketli
    motion_off: float = 25.0       # px/sn altinda motion_hold sn kalinca duragan
    motion_hold: float = 0.3
    motion_exp_hold: float = 3.0   # kisa pozlama hareketten sonra bu kadar surer (kamera ~0.5 sn'de gecebiliyor)
    local_contrast: bool = True    # yerel kontrast (gurultuyu buyutmez)
    detail: float = 1.8            # ayrinti carpani (1 = etkisiz)
    base: float = 0.7              # buyuk olcekli aydinlik farki carpani (1 = etkisiz)
    dither: bool = True            # 64 yesil basamaktaki bantlanmayi kirar
    row_fix: bool = True
    row_fix_gain: float = 3.0      # satir duzeltme bu germenin ustunde
    deep_dark: bool = True         # YZ yoksa klasik derin karanlik modu (yavas EMA + 3x3)
    deep_box: int = 3
    deep_max_gain: float = 64.0    # YZ ve derin modda germe tavani
    # YZ (varsayilan kapali: model guvenlik testlerini -kucuk hedef, uydurma- gecene kadar; ai/evaluate.py)
    ai: bool = False
    ai_on: float = 8.0             # sahne bundan fazla germe isterse YZ acilir
    ai_off: float = 6.0            # bunun altinda kapanir
    ai_max_need: float = 60.0      # bundan karanlikta klasik derin mod YZ'den iyi (14 Ara 2026 olcumu); 0.75 katinda geri doner
    ai_threads: int = 3
    ai_max_ms: float = 90.0        # YZ adimi ortalamada bundan uzun surerse YZ kapanir
    ai_model: str = "models/nvg_denoise.onnx"
    ai_weights: str = "models/nvg_denoise.npz"
    # hafizali model (0.5): yalniz ham veride; once NCS2, olmazsa islemci, olmazsa klasik modlar
    memory: bool = False
    memory_on: float = 3.0         # sahne bundan fazla germe isterse acilir
    memory_off: float = 2.0
    memory_model: str = "models/nvg_hafiza_294.onnx"       # NCS2'de calisan
    memory_spare: str = "models/nvg_hafiza_98.onnx"        # islemcide calisan yedek
    dark_map: str = "models/karanlik.npz"                   # sensorun sabit deseni (lens kapali kayit, ai/ham_bak.py)
    ncs2: bool = True
    ncs2_lib: str = "~/ncs2/lib"
    # 0.6 cekirdegi (nvg/engine.py): her isikta tek hat; yalniz ham veride. memory ve ai'nin yerine gecer
    core: bool = False
    core_table: str = "models/nvg_tablo.npz"
    core_net: str = "models/nvg_cekirdek.onnx"              # kucuk ag; bos ya da yoksa agsiz cekirdek
    core_floor: float = 0.15       # karanlik yerlerin ekrandaki en dusuk parlakligi (0-0.4)
    core_detail: float = 1.5       # ayrinti carpani (1 = guclendirme yok)
    core_long_ms: int = 0          # >0 (oneri 133): karanlikta kafa duruyorken pozlama; goruntu 1.2-3 kat iyilesir, 7.5 FPS'e iner
    core_threads: int = 3          # C yolunun kullandigi islemci cekirdegi (Pi 4'te 4 var; biri kameraya ve ekrana kalsin)
    core_net_ms: float = 45.0      # ag adimi ortalamada bundan uzun surerse 30 sn dinlendirilir
    core_ms: float = 62.0          # butun karenin islenmesi bundan uzun surerse de (15 FPS = 66 ms)
    # yan ozellikler
    osd: bool = True               # ekranin altinda kucuk yazi: mod ve FPS
    osd_scale: int = 2             # yazi boyu: 3x5 piksel harfin kac kati (2 -> 10 piksel)
    preview: bool = True           # http://<pi-ip>:<preview_port>
    preview_port: int = 8000
    record_sec: float = 0.0        # >0: bu kadar saniyede bir ekran goruntusu + durum ~/nvg_kayit/
    status_every: int = 40         # durum satiri kac karede bir
    measure: float = 0.0           # >0: bu kadar saniye olcer (nvg/measure.py), ~/nvg_olcum/ altina yazar ve cikar
    tape: float = 0.0              # >0: bu kadar saniyelik ham kareyi ~/nvg_olcum/<no>/ham.npz'ye alir ve cikar (tools/kiyas.py)

    def path(self, p):
        """goreli yollari proje kokune gore cozer"""
        p = Path(p).expanduser()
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
        if not 0 < cfg.min_fps <= cfg.fps <= MAX_FPS:
            raise SystemExit(f"0 < min_fps <= fps <= {MAX_FPS} olmali, verilen: min_fps={cfg.min_fps} fps={cfg.fps}")
        cfg.motion_ms = min(cfg.motion_ms, 1000 // cfg.fps)
        if cfg.rotate not in (0, 90, 180, 270):
            raise SystemExit(f"rotate 0/90/180/270 olmali, verilen: {cfg.rotate}")
        cfg.brightness = min(1.0, max(0.05, cfg.brightness))
        cfg.core_floor = min(0.4, max(0.0, cfg.core_floor))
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
