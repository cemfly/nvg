# NVG v4.1 — malzeme listesi ve kablolama

Adetler **Faz 1 / Faz 2** (Faz 2 = toplam). `[TEYIT]` = almadan ya da basmadan önce kumpasla ölç. Ölçülerin listesi: `v41_OLCUM_LISTESI.md`.

## 1. Elektronik

| Parça | Özellik | F1 / F2 | Not |
|---|---|---|---|
| Raspberry Pi 5 + Active Cooler + microSD | 8 GB, 32 GB+ A2 | 1 / 1 | |
| HQ kamera (IMX477, CS) | tripod ayağı sökülmüş; gece IR lambası kullanılacaksa IR filtresi de | 1 / 2 | **filtreyi sökmek geri dönüşsüz**, filtre takılıyken IR lambası işe yaramaz. Önce dış mekânda gece dene, sonra karar ver |
| 6 mm F1.2 CS lens | Ø30 × 34, kilit vidalarıyla ≤ Ø33 `[TEYIT]` | 1 / 2 | |
| Waveshare 1.28" yuvarlak ekran | GC9A01, 240 × 240 | 1 / 2 | |
| Göz merceği | v3'ten kalan Ø34 mercek `[TEYIT]` | 1 / 2 | **ikinci göz için birebir aynısından bir tane daha gerekir** |
| Kamera kablosu | Pi 5 kablosu, Standard–Mini (15p → 22p), **500 mm** | 1 / 2 | yol 450–458 mm (kafada), 475–491 mm (kaskta). **Daha kısası yetmez, uzunu sığmaz** |
| Batarya hücresi | 1S LiPo **1160100** (11 × 60 × 100 mm, ~10 000 mAh, ~160 g) | 1 / 1 | aşağıdaki şartlara bak |
| Koruma kartı (BMS) | 1S, **≥ 10 A sürekli**, en çok 12 × 44 × 4 mm | 1 / 1 | hücrenin kendi kartı ≥ 6 A ise gerekmez |
| Yük anahtarı | Pololu 2810 (15.2 × 15.2 mm, 1S'te çalışır) | 1 / 1 | sürgü yalnız bunu sürer |
| Boost | 1S giriş, 5.1 V / 5 A, en çok 22 × 46 × **7.5** mm ya da 16.5 × 47.5 × 8 mm | 1 / 1 | Türkiye'de satılan TPS61088 modülü (47.5 × 16.5 × 8) sığıyor ama 5 V'ta **3 A** veriyor. Pi 5'in çektiği akımı ölç, sonra al |
| Şarj kartı | USB-C, 1S, ≥ 2 A, en çok 17.5 × 31 mm | 1 / 1 | IP2312 (15 × 31 mm, 3 A) sığıyor. TP4056 1 A'dır, 10 saat sürer |
| Panel sürgüsü | kulaklı, delik arası 14 mm, M2 | 1 / 1 | `[TEYIT]`; akım taşımaz, küçük olabilir |
| Döner kodlayıcı | EC11, basmalı, D kesik **15 mm mil**, somunlu | 1 / 1 | üstteki taç buna oturur |
| IR LED | 850 nm, 1–3 W, 20 mm yıldız | 1 / 1 | |
| TIR lens | Ø20 × 12, 30° | 1 / 1 | `[TEYIT: yükseklik]` |
| IR sürücü | AO3400 (adaptör kartında) + **22 Ω 1 W** + 100 Ω + 100 kΩ | 1 / 1 | en çok 11 × 15 mm |
| SPI seri direnci | 33 Ω | 2 / 4 | Pi tarafında |

### Batarya: alırken üç şart

1. **Kalınlık 11 mm.** Bölmenin derinliği 13 mm. 12 mm'lik 1260100 da girer ama LiPo'nun şişme payı kalmaz, onu alma.
2. **Koruma ≥ 6 A, tercihen 10 A.** Bu ölçüdeki hücrelerin çoğu 3 A korumayla satılıyor. Pi 5 yük altında 1S'ten 4–6 A çekebilir, 3 A'lik kart kapatır. Böyleyse çıplak hücre + ayrı 10 A BMS.
3. **Küçük JST-PH fişi kes.** Yerine XT30 ya da doğrudan lehim.

## 2. Hırdavat

| Ne | Nerede | F1 / F2 |
|---|---|---|
| M2.5 × 16 ISO 7380 | ekran taşıyıcı + kamera → orta gövde (4/tüp) | 4 / 8 |
| M2 × 4 | ekran → taşıyıcı (4/tüp), **daha uzunu ekranı deler** | 4 / 8 |
| M2 × 5 havşa + M2 somun | güç sürgüsü | 2+2 / 2+2 |
| M3 × 6 havşa + kısa M3 insert (4.6 × 4.0) | tüpün çenesi (2/tüp) | 2+2 / 4+4 |
| M5 × 30 ISO 7380 + DIN 934 somun | IPD menteşesi | 2 / 2 |
| DIN 125 M5 pul | menteşe (2/menteşe) | 4 / 4 |
| DIN 6796 M5 konik yaylı pul | menteşe (1'er) + üst mafsal (1'er) | 4 / 4 |
| M2.5 × 8 | köprü kapağı, maskenin altında | 2 / 2 |
| M4 × 12 ISO 7380 + DIN 934 M4 somun | çatal alt mafsalı | 2 / 2 |
| DIN 9021 M4 geniş pul, DIN 6796 M4 | çatal alt mafsalı | 2+2 / 2+2 |
| M5 × 20 altı köşe başlı | çatal üst mafsalı | 2 / 2 |
| DIN 9021 M5 geniş pul | üst mafsal (2/yan) | 4 / 4 |
| DIN 934 M5 somun | **sağ** topuzun içi | 1 / 1 |
| DIN 985 M5 fiberli somun | **sol** topuzun içi | 1 / 1 |
| M3 × 12 setskur | indirme dayaması, iki kolda | 2 / 2 |
| M3 × 8 havşa + kısa M3 insert | arka kabuk, yastıkların altından | 4+4 / 4+4 |
| M2.5 × 5 + M2.5 insert (3.5 × 4.0) | Pi 5 → iç şasi | 4+4 / 4+4 |
| M2.5 × 6 + M2.5 insert | batarya kapağı | 2+2 / 2+2 |
| 30 mm lastik kayış, ucu cırtlı (ya da üç dilli toka) | sağ yan, kaskta arka | ~40 cm |
| 25 mm kayış, cırtlı | tepe | ~50 cm |

Dışarıda görünen vidaları ve pulları **siyah oksit** al (üst mafsal, menteşe). Parlak çelik gri gövdede sırıtıyor.

Insert'leri PLA Metal'e 190–200 °C havyayla, bastırmadan indir.

**Sarf:** siyah asetat bant (köprü–plaka arasındaki kabloya ve modüldeki ilmeğe, tek kat), 0.5–1 mm köpük (hücrenin altına), 1 mm çift taraflı köpük bant (kartlara), PTFE bant (M4 vidalara 2 tur, eğim mafsalı kendi kendine gevşemesin).

## 3. Güç

```
hücre ─18AWG─ BMS ─┬─ USB-C şarj kartı (anahtardan önce: kapalıyken de şarj olur)
                   └─18AWG─ Pololu 2810 ─18AWG─ boost (EN → VIN)
                              ▲ arka modülün altındaki sürgü
boost 5.1 V ─┬─20AWG→2×22AWG─ Pi pin 2 + 4 (5 V), pin 6 + 9 (GND)
             └─ 22 Ω 1 W ─ IR LED (+) … IR LED (−) ─ AO3400 drain
                           AO3400 source → GND · kapı ← GPIO12 (100 Ω), kapı–GND 100 kΩ
```

- İlk açılıştan önce boost çıkışını **yüksüz 5.10 ± 0.05 V** yap. Yük altında Pi'nin pin 2'sinde ≥ 5.0 V ölç.
- `config.txt`: `usb_max_current_enable=1`. EEPROM: `PSU_MAX_CURRENT=5000`, `POWER_OFF_ON_HALT=1`.
- **IR direnci 22 Ω.** LED ~160 mA çeker, sürekli yanabilir. Menzil yetmezse 10 Ω 2 W tak, ama o zaman PWM'i en çok %30 sürekli ya da %60 iki dakika yap; daha fazlası B05 takozunu yumuşatır.
- **Kapatma:** taca 5 sn bas, ekran kararınca sürgüyü çek. Sürgü gücü doğrudan keser, sistem kapanmadan çekersen SD kart bozulabilir. Yazıldı ama gerçek parçayla denenmedi (`docs/V41_YAZILIM.md`); denenene kadar SSH'la `sudo poweroff`.
- **Pil ölçüm kartı (öneri, listede yok):** MAX17048. O olmadan pil biterken uyarı alamazsın, görüntü bir anda kararır. Yeri ayrılmadı.

## 4. Pinler

**Sağ tüp = SPI0 + CAM/DISP 0** (Faz 1, bugünkü yazılım). **Sol tüp = SPI1 + CAM/DISP 1** (Faz 2). v4'e göre tek fark: üç buton gitti, yerine döner taç geldi.

| Hat | VCC | GND | DIN | CLK | CS | DC | RST | BL |
|---|---|---|---|---|---|---|---|---|
| Sağ ekran | pin 1 | pin 25 | 19 | 23 | 24 | 22 | 13 | 12 |
| Sol ekran | pin 17 | pin 20 | 38 | 40 | 11 | 16 | 18 | 33 |

| Hat | Pin (GPIO) |
|---|---|
| Taç A / B | 29 (GPIO5) / 31 (GPIO6) |
| Taç basma | 37 (GPIO26) |
| Taç ortak GND | 39 |
| IR sürücü kapısı / source | 32 (GPIO12) / 30 (GND) |

`dtparam=spi=on` ve `dtoverlay=spi1-1cs,cs0_pin=17`. Kamera 180° çevrik: `hflip=1, vflip=1`.

## 5. Kablo demeti

Öne giden 22 tel: ekran başına 8, taç 4, IR 2. **Hepsi 30 AWG silikon (Ø0.8 mm).** Yuva iki sıra 0.8 mm'lik tele göre çizildi; kalın tel sığmaz. IR hattında 30 AWG'nin kaybı 0.14 V'tur, sorun değil.

| Hat | Yol, kafada | Yol, kaskta | Al / kes |
|---|---|---|---|
| Kamera şeridi, sol / sağ | 458 / 450 mm | alçak çatal 482 / 475, yüksek 491 / 484 | 500 mm hazır |
| Ekran, 8 tel | 465 mm | 481 mm | 600 mm |
| Taç 4 tel + IR 2 tel | 415 mm | 431 mm | 550 mm |

- Ekranla gelen kablonun telleri kalındır. PH2.0 fişi tut, telleri fişe ~15 mm kala kes ve 30 AWG ekle. Ek yeri ekranın arkasındaki boşlukta kalsın, boyuna girmesin.
- **Hiçbir uç delikten geçmez.** Önce kabloyu yatır, sonra kapağı kapat. Fişleri en son tak.
- Şeridin fazlası modülün içinde, Pi'nin HDMI kenarı üstünde yatık S olur: kafada 42–50 mm, kaskta 9–25 mm.
- **Yön:** kamera ucunda kontaklar karta bakar. Pi 5 ucunda kontaklar Ethernet jakına bakar. Sağ tüpün şeridi Ethernet tarafındaki sokete, solunki HDMI tarafındakine. Ters takarsan görüntü gelmez, bozulmaz.
- Kat yerleri tek seferlik kattır, açıp yeniden katlama. Mafsal üstündeki ilmek kat değil, serbest yay (yarıçap en az 5 mm).
