"""Ana dongu: kamera -> isleme hatti (YZ dahil) -> ekran; onizleme, kayit, durum satiri.

Hata toleransi: kamera kare vermezse yeniden acilir (ekranda sonuk kirmizi kare), onizleme ve
kayit hatalari goruntuyu durdurmaz, ekran hatasinda program 1 koduyla cikar ve
tools/nvg_calistir.sh onu yeniden baslatir.
"""
import signal
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from nvg import pipeline as pl
from nvg.config import Config

MODE_NAMES = {"normal": "normal", "ai": "YZ", "deep": "DERIN KARANLIK", "memory": "HAFIZA"}


def status_line(fps, cpu, md, proc, raw=False):
    head = (f"{fps:.1f} FPS | CPU %{cpu:.0f} | pozlama {md.get('ExposureTime', 0) / 1000:.0f} ms | "
            f"analog {md.get('AnalogueGain', 0):.1f}x | ")
    if hasattr(proc, "status"):                       # 0.6 cekirdegi
        return f"{head}lux {md.get('Lux', 0):.1f} | {proc.status()}"
    s = (f"{head}ISP dijital {md.get('DigitalGain', 0):.2f}x | "
         f"lux {md.get('Lux', 0):.1f} | germe {proc.gain:.1f}x | mod {MODE_NAMES[proc.mode]}")
    if raw:
        s += " | ham"
    if proc.motion.moving:
        s += " | hareket"
    if proc.mode == "memory":
        s += f" | {proc.memory.core.name} {proc.ai_ms:.0f} ms"
    if proc.mode == "ai":
        s += f" | YZ {proc.ai_ms:.0f} ms"
    return s


def main(argv=None):
    cfg = Config.load(sys.argv[1:] if argv is None else argv)

    def log(msg):
        print(msg, flush=True)

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    denoiser = None
    if cfg.ai:
        from nvg.ai import load_denoiser
        denoiser = load_denoiser(cfg.path(cfg.ai_model), cfg.path(cfg.ai_weights), cfg.ai_threads, log)
    memory = None
    engine = None
    if cfg.core and cfg.raw:
        from nvg.engine import load as load_engine
        engine = load_engine(cfg, log)
    if cfg.memory and cfg.raw and engine is None:
        from nvg.memory import load
        memory = load(cfg, log)
    proc = pl.Processor(cfg, denoiser, log, memory, threaded=True)

    from nvg.camera import FrameSource
    from nvg.display import GC9A01, DisplayWriter, no_camera_frame
    lcd = GC9A01(cfg.spi_hz, cfg.pin_dc, cfg.pin_rst, cfg.pin_bl, cfg.brightness)
    if cfg.boot_test:
        lcd.fill(0x01E0)                              # sonuk yesil: kablolama testi
        time.sleep(0.5)
    lcd.fill(0x0000)
    writer = DisplayWriter(lcd)
    writer.start()
    overlay = None
    if cfg.osd:
        from nvg.overlay import Overlay, text as osd_text
        overlay = Overlay(scale=cfg.osd_scale, color=cfg.color)

    preview = None
    if cfg.preview:
        from nvg.preview import Preview
        preview = Preview(cfg.preview_port, log)
        if not preview.start():
            preview = None
    recorder = None
    if cfg.record_sec > 0:
        try:
            from nvg.recorder import Recorder
            recorder = Recorder(Path.home() / "nvg_kayit", cfg.record_sec, log=log)
            log(f"kayit: {recorder.dir}")
        except Exception as e:
            log(f"kayit baslatilamadi: {e}")

    src = FrameSource(cfg, log)
    src.linear = engine is not None
    n, fails, code = 0, 0, 0
    t0, c0 = time.monotonic(), time.process_time()
    t_prev = 0.0
    fps_now = None
    line = "bekleniyor..."
    try:
        while not stop.is_set():
            if writer.error is not None:
                raise RuntimeError(f"ekran hatasi: {writer.error}")
            try:
                if not src.is_open:
                    src.open()
                y, md = src.read(cfg.camera_timeout)
                fails = 0
            except Exception as e:
                fails += 1
                log(f"kamera hatasi ({fails}): {e}")
                writer.submit(no_camera_frame())        # once ekran: kapatma takilsa bile donuk kare kalmasin
                if preview is not None:
                    preview.meta = f"KAMERA YOK ({fails}): {e}"
                src.close()
                stop.wait(min(5.0, 0.5 * fails))
                continue

            ts = md.get("SensorTimestamp", 0) / 1e9
            dt = min(1.0, ts - t_prev) if 0 < t_prev < ts else 1 / cfg.min_fps
            t_prev = ts
            now = engine if engine is not None and src.raw_on else proc
            if now is engine:
                try:
                    idx = engine.process(y, md.get("ExposureTime"), md.get("AnalogueGain"), dt, md.get("FrameDuration"))
                except Exception as e:                       # goruntu durmasin: klasik modlar surdurur
                    log(f"0.6 cekirdegi durdu, klasik modlar: {e!r}")
                    engine, src.linear, now = None, False, proc
                    from nvg.raw import tone
                    y = np.float32(tone(y * src.scale))
            if now is proc:
                idx = proc.process(y, dt, src.scale)
            src.set_long(getattr(now, "long", False))
            src.set_motion(now.short)
            if cfg.rotate:
                idx = np.rot90(idx, cfg.rotate // 90)
            frame = now.lut565[idx]
            if overlay is not None:
                overlay.draw(frame, osd_text(now.mode, fps_now))
            writer.submit(frame)
            n += 1
            if preview is not None and n % 3 == 0:
                preview.rgb = now.lut_rgb[idx]
            if n % cfg.status_every == 0:
                t1, c1 = time.monotonic(), time.process_time()
                fps_now = cfg.status_every / (t1 - t0)
                line = status_line(fps_now, 100 * (c1 - c0) / (t1 - t0), md, now, src.raw_on)
                t0, c0 = t1, c1
                log(line)
                if preview is not None:
                    preview.meta = line
            if recorder is not None and recorder.due():
                recorder.offer(now.lut_rgb[idx], line)
    except Exception:
        traceback.print_exc()
        code = 1
    finally:
        proc.close()
        if memory is not None:
            memory.core.close()               # NCS2 acik kalirsa sonraki acilista ~12 sn kaybolur
        src.close()
        writer.stop()
        lcd.close()
        if recorder is not None:
            recorder.close()
    return code
