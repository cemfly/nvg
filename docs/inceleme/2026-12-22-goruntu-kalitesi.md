# Görüntü kalitesi: ne bozuktu, ne değişti (22 Aralık 2026)

Hepsi PC'de, gerçek kayıtlarla ölçüldü: sahne ve gürültü gerçek, kafa hareketi ve yürüyen insan benzetim. Pi'de ya da gözle denenmedi.

![0.5, 0.6'nın bugünden önceki ve sonraki hali](2026-12-22-goruntu.jpg)

0.5 sütunu bugün Pi'de çalışan modelin PC'deki benzetimidir (bir kare gecikmesi dahil).

## Bulunan ve düzeltilenler

| Sorun | Kök neden | Önce → sonra |
|---|---|---|
| **Karanlıkta tek ışık varken görüntü kayıyordu** | Kaba kayma puanı, karenin o penceredeki parlaklığını saymıyordu: lambayı pencereye daha çok sokan yanlış kayma doğrudan yüksek puan alıyordu. Hafızanın gürültüsü de "kayma yok" diye oy veriyordu. | Kayma hatası, sahne 010: 15°/sn'de 5,3 → 0,3 piksel, yürürken 10,1 → 1,1. Sahne 014, çeyrek ışık: %95'i 12,6 → 0,3 |
| **Işık birden değişince görüntü yarım saniye bozuluyordu** | Kapı bütün karede açılıyor, hafıza baştan kuruluyordu. | İlk karenin puanı, hep o ışıkta olsaydı alacağına oran: 8 kat sönüş 0,12 → 1,96, lamba söndü 0,18 → 1,77, lamba yandı 0,30 → 0,49, 3 kat artış 0,26 → 0,58 |
| **Ağsız çekirdek sönük yürüyeni siliyordu** | Hareket kanıtı hedefin ortasında açılıp kenarında kapalı kalıyordu. | Ekranda kalan kontrast (4×9 piksel, gürültünün 1,5 katı) 0,29–0,36 → 0,39–0,53. Gerçek sahnede yürüyen 0,75 → 0,83 |
| **Ağsız çekirdekte hayalet** | aynı | 1 gürültülük iz, 1 sn sonra: 0,43 → 0,25; 1,5 gürültülük 0,10 → 0,01 |

Ağlı 0.6'da yürüyen insan zaten 0,80–0,94'tü, değişmedi. Duran ve yavaş dönen görüntünün puanı ±%2 içinde aynı. C yolunun süresi aynı (PC, tek çekirdek 3,0 ms).

## Bakılıp sorun çıkmayanlar

- **Siyah bölgeler:** en karanlık üçte bir ekranda 40–60/255'te duruyor, siyaha giden piksel yok, ayrıntının %91–96'sı kalıyor (yalnız 010'da %62).
- **Tek piksellik parlamalar:** ham gürültü gerçekten Gauss (kare başına 5σ üstü 0,1–0,2 piksel).

## Kalan zayıflıklar

- Kafa saniyede 100 dereceden hızlı dönünce izleyici 2–3 kare kayboluyor. O sırada kare zaten 20 pikselden fazla bulanık.
- Karanlıkta kafa dönerken bulanıklığın kendisi duruyor (66 ms pozlama). Kısa pozlama bu ışıkta 1,4–3,8 kat kötü.
- Lamba yanınca ilk karede kazanç sınırlı: karanlıktan gelen hafızanın gürültüsü de parlıyor.
- Yakından biri geçerken arka plan ağlı 0,74–0,92, ağsız 0,80–1,01; tohumdan tohuma ±0,05 oynuyor.

## Tekrarlamak

`python -m ai.exam --net models/nvg_cekirdek.onnx`. Ani ışık ve izleyici hatası artık sınavın parçası.
