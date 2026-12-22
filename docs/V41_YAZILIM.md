# v4.1'in istediği yazılım

Hepsi yazıldı, sahte donanımla sınandı ve **varsayılan kapalı**. Hiçbiri gerçek parçayla denenmedi. Gövdede değişiklik yok; malzemeye tek öneri var (pil ölçüm kartı).

| Ne | Nasıl davranır | Kod | Gerçekte bakılacak |
|---|---|---|---|
| Döner taç | Çevir: parlaklık. Kısa bas: pil. 1 sn basılı tut, bırak: IR. 5 sn: kapat. Bir kademe bir adım; titreyen kontak sayılmaz | `nvg/crown.py` | alınan EC11 20 kademe / 20 darbe mi (`crown_edges=4`), 30 / 15 mi (`2`); yön tersse `crown_reverse=1` |
| Güvenli kapatma | 2,5 sn'den sonra geri sayım çıkar, bırakırsan vazgeçilir. Yetki yoksa "KAPANMADI" yazar, görüntü sürer | `nvg/power.py` | ekran karardığında kart gerçekten kapanmış mı; kaç saniye sürüyor |
| Pil | %20'de uyarır (dakikada bir). %7'de ya da yük altında 3,3 V'ta 30 sn geri sayıp kapatır; taca basmak 3 dk erteler. Kart okunamazsa uyarır ama kapatmaz | `nvg/battery.py` | 3,3 V sınırı: koruma kartının kestiği yerin üstünde kalmalı, gerçek hücreyle ölç |
| Parlaklık | %2–%100 arası 12 adım, her adım göze aynı büyüklükte | `nvg/display.py`, `nvg/pwm.py` | karanlığa alışmış gözle titreme; %2 yeterince kısık mı |
| IR | 22 Ω ile sürekli yanar. 10 Ω yazılırsa en çok %60, %30 üstü 2 dk yanıp 2 dk dinlenir | `nvg/controls.py` | program aniden ölünce (`kill -9`) LED sönüyor mu. Kameranın IR filtresi takılıyken işe yaramaz |
| 1:1 ve hiza | Büyütmeyi ölçtürür, görüntü penceresini kaydırır (dikey ±6, yatay ±49 ekran pikseli; 1 piksel ≈ 10 yay dakikası) | `nvg/calib.py`, `tools/olcek.py` | aşağıdaki iki ölçüm |
| İkinci göz | Aynı program ikinci kez çalışır, kendi kamerası ve ekranıyla. Parlaklığı sağdan izler, sağ çökerse sol sürer | `nvg/channel.py` | iki hat Pi 5'e sığıyor mu; iki gözün tonu eşit mi (ton eğrisi ortak değil) |

"Kısa bas: gece / dron" kararı duruyor ama ikinci mod yazılmadığı için kısa basma şimdilik pili gösteriyor.

## Açmak

```
--set crown=1 --set battery=1 --set ir=1          tek göz
--set channel=sol --set pair=1                    ikinci göz (ayrı sarmalayıcı satırı; sağa da --set pair=1)
```

`/boot/firmware/config.txt`:

```
dtparam=spi=on
dtparam=i2c_arm=on                                     # pil kartı
dtoverlay=pwm-2chan,pin=18,func=2,pin2=13,func2=4      # titremeyen arka ışık; sonra --set bl_hard=1
dtoverlay=spi1-1cs,cs0_pin=17                          # ikinci ekran
```

PWM satırı olmadan `bl_hard=1` verirsen program yazılım PWM'ine döner. Satır var ama yanlış pindeyse ekran karanlık kalır.

Kapatma yetkisi, Pi'de bir kez, senin şifrenle: `sudo visudo -f /etc/sudoers.d/nvg-kapat`

```
rdm ALL=(root) NOPASSWD: /usr/sbin/poweroff
```

Geri almak: `sudo rm /etc/sudoers.d/nvg-kapat`. Yetki yoksa açılışta günlüğe "KAPATMA IZNI YOK" yazar.

Pi 5'te EEPROM `POWER_OFF_ON_HALT=1` olsun, yoksa kart kapalıyken de pilden çeker.

## Pil ölçüm kartı (öneri)

Pi pili göremez: boost çıkışı pil bitene kadar 5,1 V'ta kalır, sonra koruma kartı keser ve görüntü habersiz kararır. Merdivende bunu yaşamamak için **MAX17048** kartı (I2C, ~26 × 18 mm) gerekir.

- Hücre artısı → kartın CELL ucu (yük anahtarından önce). Kartın GND'si BMS'in çıkış eksisine.
- SDA → pin 3, SCL → pin 5. İkisi de v4.1'de boş. Teller arka modülün içinde kalır, köprüye gitmez.
- Batarya bölmesinde yeri ayrılmadı. Parça elde olunca ölçülüp karar verilecek.

Alınmazsa `battery=0` kalır, gerisi çalışır.

## Görüntü gerçek boyda mı

Çizime göre görüntü 1,09 kat büyük: kamera 40,8°, göz merceğinin ardındaki ekran 44° görünüyor. İkisi de hesap, ölçüm değil. Bugünkü parçalarla ölçülebilir:

1. **Kamera.** Boyu bilinen bir şeyi (kapı, 1 m cetvel) ekranın ortasına al. Uzaklığı lensin önünden metreyle ölç. `http://RDM.local:8000`'de kaç piksel tuttuğuna bak (sayfadaki görüntü 480 piksel, ikiye böl).
2. **Göz merceği.** Programı `--set guide=200` ile çalıştır: 200 piksel aralı iki çizgi çıkar. Ekranı bir gözünle merceğin arkasından, duvarı öbür gözünle gör. Çizgilerin duvara "düştüğü" iki noktayı bantla işaretle, arasını ve duvara uzaklığını ölç.
3. `python tools/olcek.py --kamera 118 1.00 2.70 --goz 200 2.02 3.00` (kendi sayılarınla)

Büyütmeyi ve 1:1 için gereken mercek odağını yazar. Ham pencereyi büyütmek tek başına yetmiyor: 1564 piksel ister, sensörde 1520 var. Ölçmeden hiçbir şey değişmedi.

## İki gözü hizalamak (Faz 2)

En az 30 m ötede bir noktaya bak (yakında göz aralığı da kayma yapar). Sol ve sağ görüntüde noktanın pikselini oku, farkı sol göze `--set dx=… --set dy=…` olarak yaz. Dikey fark 6 pikseli (1°) geçiyorsa yazılım yetmez, tüp yerinde dönüktür.
