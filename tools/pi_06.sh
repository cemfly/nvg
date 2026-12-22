#!/bin/sh
# 0.6'yi Pi'de olcer, dener, geri alir ya da kalici yapar. Eski surum ~/nvg'de aynen durur; her olcumden sonra eski goruntu
# kendiliginden geri acilir. PC'den tools/pi_06.ps1 cagirir, elle de calisir:
#   olc                 kamerasiz: C yolu derleniyor mu, asamalar kac ms
#   olcum [sn] [ayar]   kamera ve ekranla (60 sn): FPS, gecikme, kayip kare, islemci, bellek, isi    ayar: --set ad=deger
#   olcum05 [sn]        ayni olcum, 0.5 hattiyla
#   uzun [sn]           ayni olcum arka planda (7200 sn); SSH kapanabilir, bitince: ozet
#   kayit [sn]          ham kare kaydi (30 sn): 0.5 / 0.6 kiyasi icin
#   spi [sn]            ekran kablosu, gozle: her hizda desen     halka [sn]   ekran kablosu, bit hatasi sayarak (pin 19-21)
#   ozet                son olcumun ozeti
#   dene [ayar]         yeni surumu simdi calistirir (yeniden baslatinca eski surum gelir)
#   geri                acilis satirindaki surumu calistirir
#   kalici              acilista yeni surum (eski crontab: ~/crontab_v05.yedek)
cd "$(dirname "$0")/.." || exit 1
NEW=$(pwd)
OPTS="--set raw=1 --set core=1 --set brightness=0.5"
ESKI05="--set raw=1 --set memory=1 --set ai=1 --set memory_spare=models/nvg_hafiza_294.onnx --set brightness=0.5"
LOG="$HOME/nvg.log"
OUT="$HOME/nvg_olcum.log"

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
# is ayri oturumda calisir: SSH kopsa da biter ve eski goruntu geri acilir
is() { : > "$OUT"; nohup setsid -w sh "$NEW/tools/pi_06.sh" _is "$@" >> "$OUT" 2>&1 < /dev/null & PID=$!; }
bekle() { tail -n +1 -f --pid=$PID "$OUT"; }
# ilk arguman sayi ise suredir
sure() { case "$1" in ''|*[!0-9]*) SN=$2; ATLA=0 ;; *) SN=$1; ATLA=1 ;; esac; }
hatalar() { (journalctl -k --no-pager 2>/dev/null || dmesg 2>/dev/null) | grep -icE 'unicam|csi|imx477|under-?voltage'; }

case "$1" in
  _is)
    shift
    NE=$1; shift
    [ "$NE" = goruntu ] && NE="nvg_v03.py"  # adi bu isin kendi komut satirinda gecerse durdur onu da oldurur
    durdur
    ONCE=$(hatalar)
    python3 -u "$NE" "$@"
    echo "cikis kodu $?, cekirdek gunlugunde yeni kamera/voltaj satiri: $(( $(hatalar) - ONCE ))"
    SON=$(ls -td "$HOME"/nvg_olcum/*/ 2>/dev/null | head -n 1)
    [ -n "$SON" ] && cp "$OUT" "$SON/gunluk.txt"
    eski && echo "eski goruntu geri aciliyor" ;;
  olc)
    is tools/cekirdek_hiz.py; bekle
    vcgencmd measure_temp 2>/dev/null; vcgencmd get_throttled 2>/dev/null ;;
  olcum|olcum05|uzun|kayit)
    ADIM=$1; shift
    case $ADIM in uzun) sure "$1" 7200 ;; kayit) sure "$1" 30 ;; *) sure "$1" 60 ;; esac
    [ $ATLA = 1 ] && shift
    case $ADIM in olcum05) A="$ESKI05" ;; *) A="$OPTS" ;; esac
    case $ADIM in kayit) A="$A --set tape=$SN" ;; *) A="$A --set measure=$SN" ;; esac
    # shellcheck disable=SC2086
    is goruntu $A --set preview=0 "$@"
    if [ $ADIM = uzun ]; then echo "arka planda olcuyor ($SN sn). Bitince: tools/pi_06.sh ozet"; else bekle; fi ;;
  spi)
    is tools/spi_dene.py "${2:-10}"; bekle ;;
  halka)
    is tools/spi_dene.py halka "${2:-10}"; bekle ;;
  ozet)
    if pgrep -f '[n]vg_v03\.py.*(measure|tape)=' > /dev/null; then echo "olcum hala suruyor"; tail -n 1 "$OUT"; exit 0; fi
    SON=$(ls -td "$HOME"/nvg_olcum/*/ 2>/dev/null | head -n 1)
    if [ -f "$SON/ozet.txt" ]; then echo "$SON"; cat "$SON/ozet.txt"; else echo "bitmis olcum yok"; tail -n 5 "$OUT" 2>/dev/null; exit 1; fi ;;
  dene)
    shift
    durdur
    arkada "'$NEW/tools/nvg_calistir.sh' $OPTS --set record_sec=5 $* >> '$LOG' 2>&1"
    echo "yeni surum aciliyor (ilk acilista C derlenir, ~20 sn)..."
    sleep 25
    tail -n 6 "$LOG" ;;
  geri)
    durdur
    eski && sleep 15 && tail -n 3 "$LOG" ;;
  kalici)
    [ -f "$HOME/crontab_v05.yedek" ] || crontab -l > "$HOME/crontab_v05.yedek"
    LINE="@reboot sleep 20 && $NEW/tools/nvg_calistir.sh $OPTS --set record_sec=5 >> $LOG 2>&1"
    { crontab -l | grep -v nvg_calistir; echo "$LINE"; } | crontab -
    crontab -l
    echo "geri almak: crontab ~/crontab_v05.yedek" ;;
  *)
    sed -n '4,16p' "$0"; exit 1 ;;
esac
