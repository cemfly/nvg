#!/bin/sh
# Pi'de bir kez: YZ icin onnxruntime kurulumu. sudo gerektirmeyen yollari sirayla dener.
#   1) ~/nvg/.venv (sistem paketleri gorunur: picamera2, numpy) + PyPI
#   2) internet yoksa ~/nvg/wheels/ icindeki paketler (PC'den tools/pi_gonder.ps1 kopyalar)
# Hicbiri olmazsa YZ numpy ile denenir; Pi 4'te 125-284 ms/kare surdugu icin 90 ms sinirini asar ve
# program klasik moda duser (8 Ara 2026 olcumu).
cd "$(dirname "$0")/.." || exit 1
if python3 -c "import onnxruntime" 2>/dev/null || { [ -x .venv/bin/python ] && .venv/bin/python -c "import onnxruntime" 2>/dev/null; }; then
  echo "onnxruntime zaten kurulu"; exit 0
fi
if [ ! -x .venv/bin/python ]; then
  python3 -m venv --system-site-packages .venv || {
    echo "venv olusturulamadi. Bir kez sifreyle su komutu calistir, sonra bu betigi tekrar:"
    echo "  sudo apt install -y python3-venv python3-pip"
    exit 1
  }
fi
.venv/bin/python -m pip install --quiet onnxruntime \
  || .venv/bin/python -m pip install --quiet --no-index --find-links wheels onnxruntime \
  || { echo "onnxruntime kurulamadi (internet yok ve wheels/ eksik)"; exit 1; }
.venv/bin/python -c "import onnxruntime, numpy, picamera2; print('tamam: onnxruntime', onnxruntime.__version__, '| numpy', numpy.__version__)"
