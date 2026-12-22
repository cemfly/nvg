#!/bin/bash
# butun kontroller; ayrintili cikti: ../_work/kontrol.txt
cd "$(dirname "$0")"
O=../_work/kontrol.txt; mkdir -p ../_work; : > $O
for c in "chk_static.py front rear cable" "chk_path.py" "chk_hold.py" "chk_lift.py" "chk_ilmek.py" "chk_tilt.py" "chk_bundle.py" "chk_kask.py" "cables.py" "mass.py" "chk_stl.py" "chk_ada.py" "chk_kenar.py"; do
  echo "=== $c" >> $O; python3 $c 2>&1 | grep -v -i warn >> $O
done
grep -E "===|izinsiz|serit cak|SONUC|TAKILIYOR|TUTMUYOR|mm3  |egim|kaldirma  90|toplam|TOPLAM|ON BIRIM|ARKA|HATA|Error|atilan| BAK" $O | cut -c1-260
