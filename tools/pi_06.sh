#!/bin/sh
# 0.6'yi Pi'de olcer, dener, geri alir ya da kalici yapar. Eski surum ~/nvg'de aynen durur.
#   tools/pi_06.sh olc      goruntuyu kisa sure durdurur, hizi olcer, eski goruntuyu geri acar
#   tools/pi_06.sh dene     yeni surumu simdi calistirir (yeniden baslatinca eski surum gelir)
#   tools/pi_06.sh dene --set core_net=      (ayni, agsiz)
#   tools/pi_06.sh geri     acilis satirindaki surumu calistirir
#   tools/pi_06.sh kalici   acilista yeni surum (eski crontab: ~/crontab_v05.yedek)
cd "$(dirname "$0")/.." || exit 1
NEW=$(pwd)
OPTS="--set raw=1 --set core=1 --set brightness=0.5 --set record_sec=5"
LOG="$HOME/nvg.log"

durdur() {
  touch "$HOME/nvg_dur"
  pkill -f '[n]vg_v03\.py'
  i=0
  while pgrep -f '[n]vg_v03\.py' > /dev/null && [ $i -lt 10 ]; do sleep 1; i=$((i + 1)); done
  sleep 1                                   # sarmalayici dursun, GPIO birakilsin
}
arkada() { nohup setsid sh -c "$1" > /dev/null 2>&1 < /dev/null & }
eski() {
  CMD=$(crontab -l 2>/dev/null | sed -n 's/^@reboot sleep [0-9]* && //p' | grep nvg_calistir | head -n 1)
  if [ -z "$CMD" ]; then echo "crontab'da acilis satiri bulunamadi"; return 1; fi
  arkada "$CMD"
}

case "$1" in
  olc)
    durdur
    python3 tools/cekirdek_hiz.py
    vcgencmd measure_temp 2>/dev/null; vcgencmd get_throttled 2>/dev/null
    eski && echo "eski goruntu geri aciliyor" ;;
  dene)
    shift
    durdur
    arkada "'$NEW/tools/nvg_calistir.sh' $OPTS $* >> '$LOG' 2>&1"
    echo "yeni surum aciliyor (ilk acilista C derlenir, ~20 sn)..."
    sleep 25
    tail -n 6 "$LOG" ;;
  geri)
    durdur
    eski && sleep 15 && tail -n 3 "$LOG" ;;
  kalici)
    [ -f "$HOME/crontab_v05.yedek" ] || crontab -l > "$HOME/crontab_v05.yedek"
    LINE="@reboot sleep 20 && $NEW/tools/nvg_calistir.sh $OPTS >> $LOG 2>&1"
    { crontab -l | grep -v nvg_calistir; echo "$LINE"; } | crontab -
    crontab -l
    echo "geri almak: crontab ~/crontab_v05.yedek" ;;
  *)
    sed -n '2,8p' "$0"; exit 1 ;;
esac
