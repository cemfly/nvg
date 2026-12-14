#!/bin/sh
# nvg_v03'u calistirir; program cokerse 3 sn sonra yeniden baslatir (acilista crontab'dan).
#   crontab:  @reboot sleep 20 && /home/rdm/nvg/tools/nvg_calistir.sh --set record_sec=5 >> /home/rdm/nvg.log 2>&1
#   durdur:   touch ~/nvg_dur && pkill -f '[n]vg_v03\.py'   ([n] kalibi SSH komut satirinin kendisiyle eslesmez)
#   tekrar:   tools/nvg_calistir.sh   (durdurma dosyasini kendisi siler)
# onnxruntime .venv'de olsa da sistem python3 yeterli: nvg/ai.py onu .venv'den bulur.
cd "$(dirname "$0")/.." || exit 1
rm -f "$HOME/nvg_dur"
# bir sonraki acilista gezi kaydi: touch ~/nvg_gezi_acilista  (o ana kadar goruntu calismaya devam eder)
[ -f "$HOME/nvg_gezi_acilista" ] && mv "$HOME/nvg_gezi_acilista" "$HOME/nvg_gezi"
while [ ! -f "$HOME/nvg_dur" ]; do
  # gezi: bilgisayarsiz ham kayit (tools/ham_veri.py gezi); ~/nvg_gezi silinince goruntuye doner
  if [ -f "$HOME/nvg_gezi" ]; then
    python3 -u tools/ham_veri.py gezi >> "$HOME/nvg_ham.log" 2>&1
    sleep 2
    continue
  fi
  python3 -u nvg_v03.py "$@"
  [ -f "$HOME/nvg_dur" ] && break
  echo "$(date '+%F %T') nvg_v03 cikti; 3 sn sonra yeniden baslatiliyor"
  sleep 3
done
