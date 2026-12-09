#!/usr/bin/env python3
"""Egitim/test verisi: sabit sahnede farkli karanlik seviyelerinde 240x240 Y kare yiginlari.

Kamera sabit dursun (masada). Once calisan nvg'yi durdur:
  touch ~/nvg_dur; pkill -f nvg_v03.py; pkill -f nvg_v02.py
Kullanim (~/nvg klasorunde):
  python3 tools/veri_topla.py          # isikli ortamda: 22x kazanc + kisa pozlama ile karanlik taklidi
  python3 tools/veri_topla.py --gece   # gercek karanlikta: otomatik pozlama, o anki isik
Cikti: ~/nvg_veri/<oturum>/<bolge>_<seviye>.npz  (frames uint8 (N,240,240), meta json)

Her yiginin ortalamasi egitimde "temiz" hedef, tek tek kareler gercek gurultulu girdi olur.
Bolgeler (tam kare + 4 ceyrek, 2x yakinlastirma) ayni bakis acisindan sahne cesitliligi saglar.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("LIBCAMERA_LOG_LEVELS", "*:ERROR")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nvg.camera import H, W, frame_limits, make_tuning, square_crop  # noqa: E402
from nvg.config import Config  # noqa: E402
from nvg.recorder import make_session_dir  # noqa: E402


def regions(full):
    x, y, s, _ = full
    h = s // 2
    return {"tam": full, "sol_ust": (x, y, h, h), "sag_ust": (x + h, y, h, h),
            "sol_alt": (x, y + h, h, h), "sag_alt": (x + h, y + h, h, h)}


def grab(cam, n):
    frames = np.empty((n, H, W), np.uint8)
    md = None
    for i in range(n):
        req = cam.capture_request()
        try:
            frames[i] = req.make_array("main")[:H, :W]
            md = req.get_metadata()
        finally:
            req.release()
    return frames, md


def settle(cam, exp=None, gain=None, n=40):
    """ayarlar birkac kare sonra oturur; pozlama/kazanc istenene gelene kadar bekle"""
    md = cam.capture_metadata()
    for _ in range(n):
        md = cam.capture_metadata()
        if exp is None or (abs(md["ExposureTime"] - exp) <= max(40, 0.1 * exp)
                           and abs(md["AnalogueGain"] - gain) < 0.6):
            break
    return md


def save(out, name, frames, md, extra):
    meta = {"exposure_us": md.get("ExposureTime"), "analog": md.get("AnalogueGain"),
            "digital": md.get("DigitalGain"), "lux": md.get("Lux"), **extra}
    np.savez_compressed(out / f"{name}.npz", frames=frames, meta=np.array(json.dumps(meta)))
    noise = float(frames[:30].astype(np.float32).std(axis=0).mean())
    print(f"  {name}: Y ort {frames.mean():6.2f} | gurultu {noise:.2f} | "
          f"{meta['exposure_us']} us x {meta['analog']:.1f} | lux {meta['lux']:.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=120, help="seviye basina kare")
    ap.add_argument("--katlar", default="16,32,64,128,256,512",
                    help="otomatik pozlamanin kac kati karanlik (taklit)")
    ap.add_argument("--bolgeler", default="tam,sol_ust,sag_ust,sol_alt,sag_alt")
    ap.add_argument("--gece", action="store_true", help="taklit yok, o anki gercek karanlik")
    a = ap.parse_args()

    cfg = Config()
    from picamera2 import Picamera2
    cam = Picamera2(tuning=make_tuning(cfg))
    cam.configure(cam.create_video_configuration(
        main={"size": (W, H), "format": "YUV420"}, raw={"size": (2028, 1520)},
        controls={"FrameDurationLimits": frame_limits(cfg)}))
    cam.start()
    time.sleep(2)
    full = square_crop(cam)
    out = make_session_dir(Path.home() / "nvg_veri")
    print(f"kayit: {out}  (kirpma {full})", flush=True)
    t0 = time.time()
    try:
        for name in a.bolgeler.split(","):
            cam.set_controls({"AeEnable": True, "ScalerCrop": regions(full)[name]})
            time.sleep(3)                                    # otomatik pozlama otursun
            md = settle(cam)
            e_ref = md["ExposureTime"] * md["AnalogueGain"]
            print(f"{name}: otomatik {md['ExposureTime']} us x {md['AnalogueGain']:.1f} "
                  f"(lux {md.get('Lux', 0):.2f})", flush=True)
            if a.gece:
                frames, md = grab(cam, a.n)
                save(out, f"{name}_gece", frames, md, {"bolge": name, "kat": 1, "gece": True})
                continue
            for k in (int(v) for v in a.katlar.split(",")):
                exp = int(e_ref / (k * cfg.max_analog))
                if exp < 30:
                    print(f"  {name}_k{k}: gereken pozlama {exp} us cok kisa (ortam fazla aydinlik), atlandi")
                    continue
                cam.set_controls({"AeEnable": False, "ExposureTime": exp, "AnalogueGain": cfg.max_analog})
                md = settle(cam, exp, cfg.max_analog)
                frames, md = grab(cam, a.n)
                save(out, f"{name}_k{k}", frames, md, {"bolge": name, "kat": k, "e_ref": e_ref})
    finally:
        cam.stop()
        cam.close()
    print(f"bitti: {out} ({time.time() - t0:.0f} sn). PC'ye almak icin (PowerShell):", flush=True)
    print(f"  scp.exe -r rdm@<pi-ip>:{out} C:\\Users\\Dex\\.nvg-ai\\veri\\", flush=True)


if __name__ == "__main__":
    main()
