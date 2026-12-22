"""SPI hizinda bekleyen sahte veri yolu"""
import time


class SpiDev:
    max_speed_hz, mode = 500_000, 0

    def open(self, bus, dev):
        self.bus = bus, dev

    def _wait(self, n):
        time.sleep(8 * n / self.max_speed_hz)

    def writebytes(self, b):
        self._wait(len(b))

    def writebytes2(self, b):
        self._wait(memoryview(b).nbytes)

    def xfer2(self, b):
        self._wait(len(b))
        return list(b)

    def close(self):
        pass
