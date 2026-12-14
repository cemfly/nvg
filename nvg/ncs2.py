"""Intel NCS2 (MYRIAD): OpenVINO 2022.3.2 C arayuzu, ctypes ile. Docker ya da Python paketi gerekmez.

Kitapliklar ~/ncs2/lib'de (Intel arsivinden), USB izni /etc/udev/rules.d/97-myriad-usbboot.rules.
NCS2 16 bit hesaplar; sonuc islemcidekinden biraz farklidir.
"""
import ctypes as C
import os
import time
from pathlib import Path

import numpy as np

F32 = 5                        # ov_element_type_e


def _read(p):
    try:
        return p.read_text().strip()
    except OSError:
        return ""


def reset_stick(log=print):
    """onceki program cubugu acik birakmissa (03e7:f63b) USB sifirlamasi; yoksa listede gorunmez"""
    import fcntl
    for d in Path("/sys/bus/usb/devices").iterdir():
        try:
            if (d / "idVendor").read_text().strip() != "03e7" or (d / "idProduct").read_text().strip() != "f63b":
                continue
            bus, dev = int((d / "busnum").read_text()), int((d / "devnum").read_text())
        except OSError:
            continue
        log("NCS2 acik kalmis, sifirlaniyor")
        fd = os.open(f"/dev/bus/usb/{bus:03d}/{dev:03d}", os.O_WRONLY)
        try:
            fcntl.ioctl(fd, 0x5514)                      # USBDEVFS_RESET
        finally:
            os.close(fd)
        for _ in range(40):                              # cubuk ~12 sn'de 03e7:2485 olarak doner
            time.sleep(0.5)
            if any(_read(q / "idVendor") == "03e7" and _read(q / "idProduct") == "2485"
                   for q in Path("/sys/bus/usb/devices").iterdir()):
                time.sleep(1)
                return
        return


class _Shape(C.Structure):
    _fields_ = [("rank", C.c_int64), ("dims", C.POINTER(C.c_int64))]


class _Devices(C.Structure):
    _fields_ = [("devices", C.POINTER(C.c_char_p)), ("size", C.c_size_t)]


class OpenVino:
    def __init__(self, lib):
        lib = Path(lib)
        for n in ("libopenvino.so.2232", "libopenvino_c.so.2232"):
            self.l = C.CDLL(str(lib / n), mode=C.RTLD_GLOBAL)
        self.l.ov_get_error_info.restype = C.c_char_p
        self.core = C.c_void_p()
        self.ok("ov_core_create_with_config", str(lib / "plugins.xml").encode(), C.byref(self.core))

    def ok(self, fn, *a):
        r = getattr(self.l, fn)(*a)
        if r:
            raise RuntimeError(f"{fn}: {self.l.ov_get_error_info(r).decode()}")

    def devices(self):
        d = _Devices()
        self.ok("ov_core_get_available_devices", self.core, C.byref(d))
        return [d.devices[i].decode() for i in range(d.size)]

    def load(self, path, device, x):
        """model + girdi dizisi -> calistir(), cikti(n), birak(); x'in bellegi dogrudan kullanilir"""
        model, comp, req, tin, tout = (C.c_void_p() for _ in range(5))
        self.ok("ov_core_read_model", self.core, str(path).encode(), None, C.byref(model))
        self.ok("ov_core_compile_model", self.core, model, device.encode(), C.c_size_t(0), C.byref(comp))
        self.ok("ov_compiled_model_create_infer_request", comp, C.byref(req))
        shape = _Shape()
        self.ok("ov_shape_create", C.c_int64(x.ndim), (C.c_int64 * x.ndim)(*x.shape), C.byref(shape))
        self.ok("ov_tensor_create_from_host_ptr", C.c_int(F32), shape, x.ctypes.data_as(C.c_void_p), C.byref(tin))
        self.ok("ov_infer_request_set_input_tensor", req, tin)
        ptr = C.c_void_p()

        def run():
            self.ok("ov_infer_request_infer", req)

        def output(n):
            if not ptr:                                  # bir kez alinir: her seferinde alinirsa bellek sizar
                self.ok("ov_infer_request_get_output_tensor", req, C.byref(tout))
                self.ok("ov_tensor_data", tout, C.byref(ptr))
            return np.ctypeslib.as_array(C.cast(ptr, C.POINTER(C.c_float)), (n,)).copy()

        def free():
            if ptr:
                self.l.ov_tensor_free(tout)
            self.l.ov_tensor_free(tin)
            self.l.ov_infer_request_free(req)
            self.l.ov_compiled_model_free(comp)
            self.l.ov_model_free(model)
        return run, output, free


class Ncs2Core:
    """nvg.memory cekirdegi: (1,24,120,120) -> (1,16,120,120)"""
    opened = False             # True ise program os._exit ile cikmali (libusb normal cikista cokuyor)

    def __init__(self, model, lib, shape, log=print):
        reset_stick(log)
        ov = OpenVino(lib)
        if "MYRIAD" not in ov.devices():
            raise RuntimeError("takili degil ya da USB izni yok")
        self.x = np.zeros(shape, np.float32)
        self.run, self.output, self._free = ov.load(model, "MYRIAD", self.x)
        self.ov, Ncs2Core.opened = ov, True
        self.shape = (1, 16) + tuple(shape[2:])

    def __call__(self, x):
        self.x[:] = x
        self.run()
        return self.output(int(np.prod(self.shape))).reshape(self.shape)

    def close(self):
        self._free()
        self.ov.l.ov_core_free(self.ov.core)
