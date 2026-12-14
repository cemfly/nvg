#!/bin/sh
# Ham egitim kaydi: canli goruntuyu durdurur, kaydeder, goruntuyu acilistaki ayarlarla geri acar.
#   tools/ham_veri.sh kapak      lens kapali kalibrasyon
#   tools/ham_veri.sh sahne 5    5 farkli yer
# SSH kopsa da surer; ilerleme: tail -f ~/nvg_ham.log
cd "$(dirname "$0")/.." || exit 1
if [ "$1" != "--ic" ]; then
  setsid nohup sh tools/ham_veri.sh --ic "$@" > "$HOME/nvg_ham.log" 2>&1 < /dev/null &
  echo "basladi; ilerleme: tail -f ~/nvg_ham.log"
  exit 0
fi
shift
touch "$HOME/nvg_dur"
pkill -f 'nvg_v03\.py'
for _ in 1 2 3 4 5 6 7 8; do pgrep -f 'nvg_v03\.py' > /dev/null || break; sleep 1; done
sleep 4                                  # nvg_calistir.sh durdurma dosyasini gorup ciksin
python3 -u tools/ham_veri.py "$@"
ARGS=$(crontab -l | sed -n 's/.*nvg_calistir\.sh \(.*\) >>.*/\1/p' | head -1)
echo "goruntu geri aciliyor: $ARGS"
exec tools/nvg_calistir.sh $ARGS >> "$HOME/nvg.log" 2>&1
