"""Web onizleme: ekrana giden goruntunun birebir aynisi, http://<pi-ip>:<port>.

Kimlik dogrulama yok: ayni Wi-Fi'daki herkes gorebilir. Sahada ag yoksa etkisi yok;
istenmezse NVG_PREVIEW=0.
"""
import threading
from http import server

PAGE = b"""<html><head><title>NVG ekran</title><meta charset="utf-8"></head>
<body style="margin:0;background:#000;color:#0f0;font-family:monospace">
<img id="i" style="width:480px;height:480px;border-radius:50%;image-rendering:pixelated">
<pre id="m" style="font-size:18px"></pre>
<script>
const i=document.getElementById('i'), m=document.getElementById('m');
function tick(){ i.src='snap.jpg?'+Date.now(); fetch('meta').then(r=>r.text()).then(t=>m.textContent=t); }
i.onload=()=>setTimeout(tick,150); i.onerror=()=>setTimeout(tick,1000); tick();
</script></body></html>"""


class Preview:
    def __init__(self, port=8000, log=print):
        self.port, self.log = port, log
        self.rgb = None
        self.meta = "bekleniyor..."

    def start(self):
        """sunucuyu baslatir; port doluysa uyarir ve False doner (program devam eder)"""
        try:
            import simplejpeg
        except ImportError:
            self.log("onizleme kapali: simplejpeg yok")
            return False
        outer = self

        class Handler(server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.startswith("/snap.jpg") and outer.rgb is not None:
                    body, ctype = simplejpeg.encode_jpeg(outer.rgb, quality=85), "image/jpeg"
                elif self.path == "/meta":
                    body, ctype = outer.meta.encode(), "text/plain; charset=utf-8"
                elif self.path in ("/", "/index.html"):
                    body, ctype = PAGE, "text/html; charset=utf-8"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        try:
            srv = server.ThreadingHTTPServer(("", self.port), Handler)
        except OSError as e:
            self.log(f"onizleme kapali: {self.port} portu acilamadi ({e})")
            return False
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True, name="onizleme").start()
        return True
