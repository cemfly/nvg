#!/bin/sh
# nvg_v03'u calistirir; program cokerse 3 sn sonra yeniden baslatir (acilista crontab'dan).
#   crontab:  @reboot sleep 20 && /home/rdm/nvg/tools/nvg_calistir.sh --set record_sec=5 >> /home/rdm/nvg.log 2>&1
#   durdur:   touch ~/nvg_dur && pkill -f '[n]vg_v03\.py'   ([n] kalibi SSH komut satirinin kendisiyle eslesmez)
#   tekrar:   tools/nvg_calistir.sh   (durdurma dosyasini kendisi siler)
# onnxruntime .venv'de olsa da sistem python3 yeterli: nvg/ai.py onu .venv'den bulur.
cd "$(dirname "$0")/.." || exit 1
rm -f "$HOME/nvg_dur"
while [ ! -f "$HOME/nvg_dur" ]; do
  python3 -u nvg_v03.py "$@"
  [ -f "$HOME/nvg_dur" ] && break
  echo "$(date '+%F %T') nvg_v03 cikti; 3 sn sonra yeniden baslatiliyor"
  sleep 3
done
