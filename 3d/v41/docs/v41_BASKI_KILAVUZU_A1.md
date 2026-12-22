# NVG v4.1 — Bambu Lab A1, 0.4 nozzle baskı kılavuzu

## Dosyalar

| Proje | Filament | Ne |
|---|---|---|
| `bambu/NVG41_1_PLA_Metal.3mf` | PLA Metal Iron Gray | 8 tabla, asıl iş |
| `bambu/NVG41_2_TPU95A.3mf` | TPU 95A (95A HF de olur) | 5 tabla, esnek parçalar |
| `bambu/NVG41_3_PETG_ic_sasi.3mf` | PETG | elinde varsa. O zaman PLA projesinin 4. tablasını basma |

Dizilim, yön, dikiş yeri, brim, destek ve parça başına ayar dosyanın içinde. Aç, tablayı seç, dilimle, bas.

**PLA projesi Bambu Studio'da açıldı:** 8 tabla uyarısız dilimlendi, süreler oradan. Sonradan arka kabuğa 1 gramlık bir iç dudak eklendi; o tabla, TPU ve PETG orada açılmadı, parçaları PrusaSlicer'da dilimlendi. `~` ile yazılan süreler onun tahmini. Açınca kırmızı uyarı çıkarsa basma.

## Sıra ve süre

| Tabla | İçinde | Süre | Gram (destek dahil) |
|---|---|---|---|
| **PLA 0** | deneme parçaları (D1–D6) | 2 sa 48 dk | 32 |
| **PLA 1** | sağ tüp + kör göbek | 5 sa 13 dk | 49 |
| **PLA 2** | köprü, kapak, çatal, çekirdek, taç, iki topuz, IR takozu | 10 sa 1 dk | 81 |
| **PLA 3** | arka kabuk | ~8 sa 30 dk | 72 |
| **PLA 4** | iç şasi, batarya kapağı | 5 sa 11 dk | 45 |
| **PLA 5** | sol tüp (Faz 2) | 5 sa 3 dk | 48 |
| **PLA 6** | kask takımı, orta boy | 3 sa 47 dk | 32 |
| **PLA 7** | kaskın öbür boyları | 7 sa 28 dk | 75 |
| **TPU 1** | göz ve ön lastik, maske, çatal kapağı, ped, kanat, tapalar | ~4 sa 35 dk | 39 |
| **TPU 2** | kablo bandı, iç kapağı, dört arka yastık | ~6 sa 55 dk | 65 |
| **TPU 3** | sol tüpün lastikleri (Faz 2) | ~1 sa 50 dk | 12 |
| **TPU 4** | kask pedi, uzun çatalın kapağı, ikinci kanat | ~2 sa 25 dk | 23 |
| **TPU 5** | yüksek çatalın kapağı | ~25 dk | 4 |
| **PETG** | iç şasi, batarya kapağı, IR takozu | ~4 sa 35 dk | 49 |

- **Faz 1, kafada:** PLA 0–4 + TPU 1–2. Metal PLA ~280 g, TPU ~105 g.
- **Hepsi:** metal PLA ~435 g, TPU ~145 g. 1 kg makara yeter.
- **Sıra:** PLA 0 → kuponları dene (`v41_OLCUM_LISTESI.md`) → PLA 1 → TPU 1 → PLA 2 → PLA 3 → PLA 4 → TPU 2. Faz 2 ve kask en sona.

## Ayarlar (dosyada hazır, bilgi olsun)

| | PLA Metal | TPU 95A | PETG |
|---|---|---|---|
| Taban profil | 0.12 High Quality | 0.16 High Quality | 0.16 High Quality |
| Duvar | 3 (kancada 5, iç şaside 4) | 3 (bant ve kanatta 4, yastık ve pedde 2) | 4 |
| Dış / iç duvar hızı | 45 / 110 mm/s | 30 / 40 | 50 / 90 |
| Dolgu | %20 | %20 (bant ve kanat %100, yastık %10, ped %12) | %25 |
| Üst / alt katman | 6 / 5 | profil | profil |
| Destek | ağaç: B01, B02, C01, C03, R01, K02 | yok | yok |
| Kurutma | 55 °C, 8 saat | 70 °C, 8 saat | kutudaki değer |
| Tabla | Textured PEI | Textured PEI | Textured PEI |

- **Dış duvar bilerek yavaş.** PLA Metal'de hız değişimi parlaklık farkı yapar, çizgi gibi görünür.
- **Filamenti kurutmadan basma.** Nemli PLA Metal pütürlü, nemli TPU ipliksi çıkar.
- **TPU 95A'yı AMS lite'tan verme,** makarayı doğrudan extrudere bağla.
- PLA Metal'e sertleştirilmiş nozzle gerekmez.

## Dikkat isteyen parçalar

| Parça | Neden | Ne yap |
|---|---|---|
| R02 iç şasi | 112 mm yüksek, ince ayakta duruyor | 8 mm brim var, kaldırma. Hızı artırma. |
| R01 arka kabuk | destek yalnız içeride | desteği soğuyunca sök, ağız kenarına asılma |
| C01, C03, B01, B02 | destek alt ve iç yüzde | soğuyunca pense ile, küçük parçalar hâlinde |
| K04, K05 kancalar | küçük taban, yük taşıyor | 5 mm brim ve 5 duvar hazır, azaltma |
| C11, R05 küçük tapalar | tabana az değiyor | 3 mm brim var, bıçakla al |
| B04 taç, C05 topuz | kare tırtık | desteksiz basılır, dişlerin altını zımparalama |
| C07 kablo bandı | %100 dolu TPU, 221 mm uzun | tablayı baştan başa kaplıyor, uçları kalkmasın: tablayı iyi temizle, ilk katmanı izle |
| T01, T02, T03 | en çok görünen yüzeyler | dikiş alta ve arkaya toplandı, parçayı döndürme |

## Isı

- PLA Metal ~62 °C'de yumuşar. **Güneşte ya da arabada bırakma.**
- PETG'n varsa iç şasiyi ve B05 IR takozunu ondan bas. Isınan iki yer orası.
- İlk çalıştırmada kapalı modülle 20 dakika yük altında `vcgencmd measure_temp` bak. 80 °C'yi geçerse dur.

## Hangi parçadan kaç tane

| Faz 1 | Faz 2 için ek |
|---|---|
| T01, T02, T09 **SAG** · T03, T04, T05, T06a–d, T07, T08 | T01, T02, T09 **SOL** · T03, T04, T05, T06a–d, T07, T08 |
| B01–B05 · B06 ve B07 yalnız Faz 1'de · C01–C11 (C05 ve C06 ikişer) · R01–R05 | — |

**Kask:** K01, K02 + K03, bir K04, bir K05, ikinci bir C09 ve C11. Hangi boy: `v41_OLCUM_LISTESI.md`.
