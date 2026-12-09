#!/usr/bin/env python3
# nvg_view.py - kamerayi tarayicidan canli izleme (MJPEG) + pozlama bilgisi
# Ac: http://<pi-ip>:8000   Kapat: Ctrl+C
import io
import os
import socketserver
import threading
import time
from http import server

os.environ.setdefault("LIBCAMERA_LOG_LEVELS", "*:ERROR")

from picamera2 import Picamera2
from picamera2.encoders import JpegEncoder
from picamera2.outputs import FileOutput

PAGE = b"""<html><head><title>NVG canli</title></head>
<body style="margin:0;background:#000;color:#0f0;font-family:monospace">
<img src="stream.mjpg" style="width:100%;max-width:960px;display:block">
<pre id="m" style="font-size:18px"></pre>
<script>setInterval(()=>fetch('meta').then(r=>r.text()).then(t=>m.textContent=t),1000)</script>
</body></html>"""


class StreamingOutput(io.BufferedIOBase):
    def __init__(self):
        self.frame = None
        self.condition = threading.Condition()

    def write(self, buf):
        with self.condition:
            self.frame = buf
            self.condition.notify_all()


output = StreamingOutput()
meta_text = "bekleniyor..."


class Handler(server.BaseHTTPRequestHandler):
    def _send(self, body, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(PAGE, "text/html")
        elif self.path == "/meta":
            self._send(meta_text.encode(), "text/plain; charset=utf-8")
        elif self.path == "/stream.mjpg":
            self.send_response(200)
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
            self.end_headers()
            try:
                while True:
                    with output.condition:
                        output.condition.wait()
                        frame = output.frame
                    self.wfile.write(b"--FRAME\r\n")
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(frame)))
                    self.end_headers()
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
            except Exception:
                pass
        else:
            self.send_error(404)

    def log_message(self, *args):
        pass


class StreamingServer(socketserver.ThreadingMixIn, server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def meta_loop(cam):
    global meta_text
    while True:
        md = cam.capture_metadata()
        meta_text = (f"pozlama {md.get('ExposureTime', 0) / 1000:.1f} ms | "
                     f"analog kazanc {md.get('AnalogueGain', 0):.1f}x | "
                     f"dijital {md.get('DigitalGain', 0):.2f}x | "
                     f"lux ~{md.get('Lux', 0):.1f}")
        print(meta_text, flush=True)
        time.sleep(1)


cam = Picamera2()
cam.configure(cam.create_video_configuration(
    main={"size": (640, 480)},
    raw={"size": (2028, 1520)},
    controls={"FrameRate": 30},
))
cam.start_recording(JpegEncoder(), FileOutput(output))
threading.Thread(target=meta_loop, args=(cam,), daemon=True).start()
print("Tarayicida ac: http://<pi-ip>:8000  (Ctrl+C ile kapat)", flush=True)
try:
    StreamingServer(("", 8000), Handler).serve_forever()
except KeyboardInterrupt:
    pass
finally:
    cam.stop_recording()
