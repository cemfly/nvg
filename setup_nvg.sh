#!/bin/bash
echo "===== SISTEM ====="
grep PRETTY_NAME /etc/os-release
echo "===== KAMERA ====="
rpicam-hello --list-cameras 2>&1 | head -6
echo "===== SPI ====="
sudo raspi-config nonint do_spi 0 && echo "SPI acildi"
echo "===== PAKETLER (1-3 dk surebilir) ====="
sudo apt-get update -qq
sudo apt-get install -y -qq --no-install-recommends python3-picamera2 python3-spidev python3-numpy python3-gpiozero > /tmp/apt.log 2>&1 && echo "paketler tamam" || { echo "PAKET HATASI:"; tail -15 /tmp/apt.log; }
python3 -c "import picamera2, spidev, numpy, gpiozero; print('python modulleri tamam')"
echo "===== TEST FOTOGRAFI ====="
rpicam-still -n -t 1500 --width 640 --height 480 -o ~/test.jpg > /tmp/still.log 2>&1 && ls -la ~/test.jpg || { echo "KAMERA HATASI:"; tail -10 /tmp/still.log; }
echo "===== BITTI ====="
