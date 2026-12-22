# SolidWorks montajı ve görüntüler

`docs/gorsel/` altındaki gövde görüntüleri buradan çıktı (SolidWorks 2024). Çizim değişince yeniden almak için:

1. Parçaları çıkar: `python3 3d/v41/cad/solidworks/parca_cikar.py <klasör>`
2. İki `.swb` dosyasını o klasöre kopyala, içlerindeki `K = "C:\…"` satırına o klasörü yaz (sonunda `\`).
3. SolidWorks'te Tools > Macro > Run > `nvg_montaj.swb`. 74 parçayı içeri alır, `NVG_v41_montaj.SLDASM`'i kurar. ~30 saniye.
4. Klasöre `komut.txt` koy, `nvg_goruntu.swb`'yi çalıştır. Komutları sırayla yapar, dosyayı siler, yenisini bekler (15 dakika sessizlikte kendiliğinden biter). Ne yaptığı `log.txt`'de.

Parçalar grafik gövde olarak gelir: bakmak, kesit almak ve görüntü çıkarmak için. Ölçü değişikliği `cad/p41.py`'de yapılır, SolidWorks'te değil.

## komut.txt

Her satır bir komut, alanlar `|` ile ayrılır, satır sonu CRLF:

```
sec|NVG_v41_montaj.SLDASM
sabitle
sahne|\scenes\01 basic scenes\11 white kitchen.p2s
cek|kafada_on|on,arka,kayis,manken||||1|10|-35|4800|3000|1|1
cek|tup_ici|on|<sol tüp dışındaki parçalar>|T01_kovan_SOL,T02_orta_govde_SOL|0.8|1|18|-60|4800|3000|1|0
montaj|NVG_v41_tup_patlak.SLDASM|patlat.txt
kaydet
bitir|
```

`cek` alanları: ad, görünen gruplar, gizlenecek parçalar, saydam parçalar, saydamlık, bakış (1 önden), aşağı eğim (°), dönüş (°), en, boy, büyütme, perspektif. Görüntü `goruntu/<ad>.bmp` olur.
