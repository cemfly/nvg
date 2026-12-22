# NVG v4.1 — baskıdan önce ölç

Elde olmayan parçaların ölçüsü üretici verisinden ya da yaygın ölçüden alındı. Kumpasla bak. Sağdaki sınırın dışındaysa **basma**: `cad/p41.py`'de tek sayı değişir, parça yeniden çıkar.

## Mutlaka (yanlışsa parça çöpe gider)

| # | Ne | Çizimdeki | Kabul | Etkilediği parça | Parametre |
|---|---|---|---|---|---|
| 1 | Göz merceği çapı | 34.0 | 33.7–34.2 | T01, T05, T06 | `EP_D` |
| 2 | Göz merceği kenar kalınlığı | 3.0 | 2.5–3.5 | T05, T06 | `EP_EDGE_T` |
| 3 | Göz merceği odağı | 40 | 38–41 | T01'in boyu | `EP_F` |
| 4 | 6 mm lens: çap × dişten öne boy | 30 × 34 | kilit vidalarıyla ≤ 33 × 36.5 | T03 | `LENS_D`, `LENS_L` |
| 5 | EC11: gövde, diş, gövdeden mil ucuna | 12.4 × 13.4 × 6.8, M7, 15 | mil 14.5–15.5 | B02, B04 | `ENC_*` |
| 6 | Batarya hücresi | 60 × 100 × 11 | ≤ 60.5 × 101 × 11.5 | R02, R03 | `CELL_*` |

**Odağı nasıl ölçersin:** merceği pencereye tut, uzaktaki bir binanın görüntüsünü duvara ya da kâğıda net düşür, mercek–kâğıt arasını ölç. Güneşle yapma: yakar, gözüne de zarar verir.

## Kontrol et (payı var)

| # | Ne | Çizimdeki | Not |
|---|---|---|---|
| 7 | Ekran modülü: dış çap, kart arkasından fişin tepesine | Ø37.5, 5.6 + fiş | Waveshare'in 3B dosyasından |
| 8 | HQ kart: 38 × 38, delik arası 30 | aynı | tripod ayağı **sökülü** olmalı |
| 9 | TIR lens yüksekliği | 12 | 11–12 olur, eksik kalan B05'in altına şimlenir |
| 10 | Panel sürgüsü: delik arası 14, gövde ≤ 8.8 × 5.4 | aynı | M2 × 5 + somun |
| 11 | Boost ≤ 22 × 46 × 7.5 ya da 16.5 × 47.5 × 8, BMS ≤ 12 × 44 × 4, şarj kartı ≤ 17.5 × 31 | aynı | köpük bantla tutuyor, yeri kayabilir |
| 12 | Active Cooler takılı Pi 5'in en yüksek noktası (karttan) | Ethernet / USB 16, soğutucu 13.5 | kabukta 5 mm pay var |

## Kask takacaksan iki ölçü

1. **Kenar kalınlığı:** kaskın ön kenarında, dış yüzden içteki süngere kadar.
2. **Kenar yüksekliği:** kask kafandayken göz bebeğinden ön kenara kadar, dik. Aynanın karşısında cetvelle.

| Kenar kalınlığı | Kanca |
|---|---|
| ≤ 9 mm | K04S, K05S |
| 9–19 mm | K04M, K05M |
| 19–31 mm | K04L, K05L |

| Kenar yüksekliği | Çatal + kapağı | Ön kanca |
|---|---|---|
| 33–40 mm | K02A + K03A | `inis13` |
| 41–48 mm | K02A + K03A | `inis6` |
| 49–56 mm | K02B + K03B | `inis6` |

Kenar 56 mm'den yüksekse bu takım uymaz: 500 mm kablo yetişmiyor.

## Kuponlar (ilk tabla, 2 sa 48 dk)

| Kupon | Neyi dener | Geçti sayılır |
|---|---|---|
| D1 | insert ve vida delikleri | insert düz iniyor, M2.5 elle zorlanarak dönüyor. Olmazsa hangi nokta sayılı delik iyiyse onu yaz |
| D2 | mercek yuvası, T05 ve T06 halkaları, T07 lastiği | mercek kendi ağırlığıyla iniyor, sallanmıyor |
| D3a + D3b | siperliğin it-çevir kilidi | 24° dönüp duruyor, sallanmıyor |
| D4 | EC11 + somun + taç | taç rahat dönüyor, basınca geri geliyor |
| D5a + D5b | üst mafsal: pullar, somun, topuz | sıkınca kaymıyor, gevşetince akıyor |
| D6 | kamera şeridini 45° katlama mastarı | şerit iki kenarın arasına oturuyor |
