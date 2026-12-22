# NVG v4.1 — sonuç raporu

Çizim, baskı projeleri ve kılavuz bitti. **Basmadan önce iki şey:** `v41_OLCUM_LISTESI.md`'deki 6 ölçüyü al, sonra yalnız 0. tablayı (deneme parçaları, 2 sa 48 dk) bas. Kuponlar oturursa gerisine geç.

## İstenenler

| İstek | Sonuç |
|---|---|
| Üstteki düğmeler ve tüplerin en dış halkası kare tırtıklı | Taç, iki topuz, her tüpün iki ucundaki halka. Diş 2–2.1 mm, derinlik 0.9–1.05 mm. |
| Alın plakası kasklara da takılsın | Tek plaka (C03), dört yanında aynı yuva. Kafada bant, kaskta kanca takılıyor. Kaskı delmiyor. **Gerçek kaskta denenmedi.** |
| A1, 0.4 nozzle, yüksek kalite, tabla dizilimi | 3 proje, 14 tabla. PLA projesi Bambu Studio'da açıldı, 8 tabla uyarısız dilimlendi. Sonradan arka kabuğa 1 gramlık bir iç dudak eklendi, tüp kovanının dışındaki kanatçığın ucu yumuşatıldı. O tablalar (1, 3, 5) orada yeniden dilimlenmedi. TPU ve PETG projeleri de orada açılmadı. |
| Kablolar sırıtmasın | 220 yönden tarandı: dışarıdan kablo görünmüyor. Yalnız arka modülün hava deliklerinden içerideki teller seçiliyor. **Bunun için iki yeri siyah bantla sarman gerekiyor** (montaj kılavuzu, sayfa 4 ve 8). |
| Vidalar iç içe geçmesin | Bütün vida, somun, pul ve insert modelde. IPD 58 / 64 / 70'te sıfır çakışma, 59 takma yolunun hepsi açık. |
| İki kol | U çatal, her gözün üstünde bir kol ve bir topuz. |

## Bir önceki çizimin (v4) hataları

| v4'te | v4.1'de |
|---|---|
| Kamera ve ekran vida başları 0.6 mm iç içe | İkisi tek vida takımıyla bağlı, çakışacak ikinci takım yok |
| Arka kutunun tepsisi 6.7 mm çarpıyor, takılmıyor | Pi, batarya ve kartlar ayrı iç şaside, kabuk üstünden geçiyor |
| Kamera kablosu 504–519 mm yol istiyor | Kafada 450–458, kaskta 475–491. 500 mm yetiyor |
| Sağ tüp 48°'de kola çarpıyor | Tüpler çatalla birlikte 0–120° kalkıyor, çarpma yok |
| Kablo girişleri imkânsız | Hiçbir kablo delikten geçmiyor: yatır, kapağı kapat |
| Tahmin edilebilir, kare görünüş | Yumuşak gövde, tek kenar dili, dışarıda vida yok (mafsallar hariç) |

## Bağımsız inceleme

Çizim bitince baştan sona ayrıca incelendi, 28 bulgu çıktı. 22'si çizimde ya da malzeme listesinde düzeltildi. Altısı bilinmesi gereken sınır:

- **IR:** plastik LED'in ısısını atamıyor. 22 Ω direnç bunu çözüyor, alüminyum soğutucu eklenmedi.
- **Kafadan kaska geçiş** 20–30 dakika sökme ister. Hızlı geçiş yok.
- **Eğim ±12°.** 15°'de göz lastiği plakaya değiyor.
- **Kamera şeridi** köşelerde 1–2.5 mm yarıçapla katlanıyor. Bir kere katla, açma.
- **Netlik halkasını** (T06) tüpü köprüye takmadan önce masada seç.
- **Arka kabuğun vidaları** yastıkların altında. Yastıklar elle çekilip çıkıyor.

## Tutmayan hedefler

| | v4 | Hedef | v4.1 |
|---|---|---|---|
| Tüp boyu | 134.9 mm | ≤ 122 | 123.5 |
| Arka modülün kafadan çıkıntısı | 57 mm | ≤ 32 | 43 |
| Ön birim, kalkan kısım | ~480 g* | ≤ 330 g | ~440 g |
| Arka modül | ~460 g* | ≤ 380 g | ~415 g |
| Ön ağırlık merkezi, göz merceğinden | 61 mm | ≤ 52 | 57 |

*v4'te yazan 341 + 390 g yanlıştı, baskı ağırlığı hatalı formülle hesaplanmıştı. Tablodakiler düzeltilmiş hali.

**v4.1 hafif değil:** toplam ~940 g, tek tüple ~770 g (kayış ve kablo hariç). v4'ten en fazla 30–40 g az. Bunun 547 gramı satın alınan parça, plastikten kısmak pek düşürmez.

## Denenmeyenler

- Hiçbir parça basılmadı. Mukavemet ve ısı hesap, deney değil.
- Kask takılıyken koruması sınanmış sayılmaz. Motorda, bisiklette, tırmanışta kullanma.
- Göz merceği, lens, enkoder, batarya ve sürgünün gerçek ölçüsü henüz alınmadı.
- v4.1'in yazılımı (taç, IR, güvenli kapatma, pil, ikinci göz) yazıldı ama gerçek parçayla denenmedi: kökteki `docs/V41_YAZILIM.md`.
- Alışverişten önce kökteki `docs/DURUM.md`'ye bak: hangi parça neyi bekliyor orada.

## Sıra

1. 6 ölçü → `v41_OLCUM_LISTESI.md`
2. PLA projesi, 0. tabla → kuponları dene
3. Hırdavat ve kablo → `v41_MALZEME_VE_KABLO.md`
4. Faz 1'i bas → `v41_BASKI_KILAVUZU_A1.md`
5. Topla → `v41_MONTAJ_KILAVUZU.pdf`
