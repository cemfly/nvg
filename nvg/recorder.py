"""Saha kaydi: belli araliklarla ekran goruntusu (JPEG) ve durum satiri.

~/nvg_kayit/001, 002, ... (Pi'de saat pili yok; internetsiz saat kayabilir, sira numarasi kaymaz).
Yazma ayri is parcacigindadir; hata olursa kayit durur, goruntu akmaya devam eder.
"""
import queue
import threading
import time
from pathlib import Path


def make_session_dir(base):
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    nums = [int(d.name) for d in base.iterdir() if d.is_dir() and d.name.isdigit()]
    path = base / f"{max(nums, default=0) + 1:03d}"
    path.mkdir()
    return path


class Recorder:
    def __init__(self, base, every_sec, encode=None, log=print):
        if encode is None:
            import simplejpeg
            encode = lambda rgb: simplejpeg.encode_jpeg(rgb, quality=90)   # noqa: E731
        self.every, self.encode, self.log = float(every_sec), encode, log
        self.dir = make_session_dir(base)
        self.failed = False
        self.n = 0
        self.t0 = time.monotonic()
        self.t_last = None
        self._q = queue.Queue(maxsize=3)
        self._thread = threading.Thread(target=self._run, daemon=True, name="kayit")
        self._thread.start()

    def due(self):
        return not self.failed and (self.t_last is None or time.monotonic() - self.t_last >= self.every)

    def offer(self, rgb, line):
        """kayit zamani geldiyse kareyi kuyruga birakir (kopya); kuyruk doluysa atlar"""
        if not self.due():
            return
        self.t_last = time.monotonic()
        self.n += 1
        item = (self.n, self.t_last - self.t0, time.strftime("%H:%M:%S"), rgb.copy(), line)
        try:
            self._q.put_nowait(item)
        except queue.Full:
            pass

    def _run(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            n, t, clock, rgb, line = item
            try:
                (self.dir / f"{n:05d}.jpg").write_bytes(self.encode(rgb))
                with open(self.dir / "log.txt", "a", encoding="utf-8") as f:
                    f.write(f"{n:05d} t+{t:.0f}s {clock} | {line}\n")
            except Exception as e:
                self.failed = True
                self.log(f"kayit durdu: {e}")
                return

    def close(self, timeout=2.0):
        try:
            self._q.put(None, timeout=timeout)
        except queue.Full:
            pass
        self._thread.join(timeout)
