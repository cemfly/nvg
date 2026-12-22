# NVG v4.1 — tasarım kararları

Neyin neden seçildiği. Ölçülerin hepsi `cad/p41.py`'de.

## İsteklerle ilgili

| Karar | Neden |
|---|---|
| Kare tırtık: taç (24 diş), iki topuz (22), her tüpün iki ucundaki halka (40). Diş 2–2.1 mm, derinlik 0.9–1.05 mm. | 0.4 nozzle'da temiz çıkan en küçük kare bu. Dişlerin altı 45° pahlı, desteksiz basılır. |
| Tırtıklı iki tüp halkası TPU, diğerleri PLA Metal. | Biri yüzüne, öbürü masaya ve duvara değiyor. |
| Alın plakası artık "çekirdek" (C03): dört yanında **aynı** yuva var. Bant, kanat, tepe bağlantısı ve kask kancası aynı yuvaya girer. | Kafa ve kask için tek plaka basıyorsun. Kaska geçince dört parça değişiyor. |
| Kask kancası 3 ağız (9 / 19 / 31 mm) × 2 iniş, çatal 2 boy. | Kask kenarı kaskına göre değişiyor. İki ölçü alıyorsun, tablodan seçiyorsun. |
| Kaska delik yok, yapıştırıcı yok. | Kabuğu delmek kaskı bozar. |
| Kablo çekirdeğin ve bandın **içinden** gidiyor. | Dışarıdan giden kablo çirkin duruyordu. Açıkta kalan tek yer kaldırma mafsalının üstündeki ilmek: üstünü C02'nin dili örtüyor, yanı da siyah bantla sarılıyor. Arka kabuğun ağzında kabloyu örten bir iç dudak var. |
| İki topuz da aynı parça. Sağda düz somun (gevşet–kaldır–sık), solda fiberli somun (bir kere ayarla). | Tek topuzla sıkınca karşı yan boşta kalıyordu. |

## Mekanik

| Karar | Neden |
|---|---|
| Mafsallarda metal kovan yok. Geniş çelik pul + konik yaylı pul var. | Özette "kovan" yazıyordu, yanlıştı: kovan, kolu sıkmayı engellerdi. PLA sünse de yaylı pul sıkılığı korur. |
| İndirme dayaması iki kolda da setskur. | Hep aynı yere iniyor, açısını alttan alyanla ayarlıyorsun. |
| Kamera ve ekran tek vida takımıyla bağlı (4 × M2.5 × 16). | v4'te iki ayrı takımın başları birbirine giriyordu. |
| Sağ ve sol tüp ayna; T01, T02, T09 ikişer dosya. | Kablo burun tarafından çıkıyor, tek dosya olmuyordu. |
| Ekran telleri 30 AWG. | 22 tel yan yana ancak bu kalınlıkta sığıyor. |
| Batarya için tek hücre 11 × 60 × 100 önerisi. | Arka modül ince kalsın. |
| IR direnci 22 Ω (10 Ω değil). | 10 Ω'da LED 1 W'a yakın çeker ve plastiğin içinde pişer. 22 Ω'da yazılım çökse bile akım ~160 mA'de kalır. |

## Baskı

| Karar | Neden |
|---|---|
| PLA Metal 0.12 mm, dış duvar 45 mm/s. | Metalik filamentte katman çizgisini ve parlaklık farkını en aza indiren ayar bu. |
| İç şasi (R02, R03) ve IR takozu (B05) için ayrı PETG projesi. | Isınan yerler. PETG yoksa PLA projesinden de basılıyor. |
| Destek yalnız iç ve alt yüzlerde. | Görünen yüze destek izi gelmesin. |
| Ayrı bir 0. tabla: 8 deneme parçası. | 3 saatlik baskıyla delik, mercek, taç, siperlik ve mafsal oturuyor mu görürsün. |
| Proje Bambu Studio'da açılıp denendi. | PLA projesinin 8 tablası uyarısız dilimlendi. İki hata yakalanıp düzeltildi: tabla adındaki `:` ve yanlış tabla tipi. Sonradan arka kabuk (3. tabla) ve tüp kovanlarının kanatçığı (1. ve 5. tabla) biraz değişti, onlar orada yeniden dilimlenmedi. TPU ve PETG projeleri de orada açılmadı. |

## Yazılımda gerekenler

Taç, IR, kapatma, pil uyarısı, Pi 5 ham verisi, ikinci göz ve hiza yazıldı, gerçek parçayla denenmedi. Nasıl açılır, neye bakılır: `docs/V41_YAZILIM.md`. Buradaki liste çizim sırasındaki isteklerdir:

- **Taç:** A = GPIO5, B = GPIO6, basma = GPIO26, dahili pull-up. Çevir: parlaklık. Bas: gece / dron. 1 s basılı tut: IR.
- **Kamera numarası:** sağ ve sol ters çıkarsa kabloyu sökme, `camera_num` değerlerini değiştir.
- **Görüntü:** kamera ters takılı, `hflip=1, vflip=1`.
- **Pi 5 ham veri:** Pi 5 pikselleri 16 ile çarpılmış verir. `nvg/raw.py` artık bunu biçimden anlıyor.
- **Güvenli kapatma:** taca 5 sn basınca kapansın.
- **İkinci kanal (Faz 2):** ikinci kamera ve ekran, tüp başına kırpma kaydırarak hiza.
- **Ölçek:** görüntü 1:1 değil, ~1.09 kat büyük. Göz merceğinin odağı ölçülünce ayarlanır.
- **IR:** 22 Ω ile sürekli yakılabilir. Menzil yetmez de 10 Ω takarsan PWM en çok %30 (sürekli) ya da %60 (2 dakika, sonra kendiliğinden kapansın).

## Bilerek yapılmayanlar

- **STEP yok.** Biçimler yazılımla üretildi, yalnız STL ve 3MF var. SolidWorks'e STL'ler grafik gövde olarak alınır (`cad/solidworks/`).
- **Alüminyum IR soğutucu yok.** 22 Ω dirençle gerek kalmıyor, menzil yetmezse yeniden bakılacak.
- **Kafa–kask hızlı geçişi yok.** Kablo içeriden gittiği için 20–30 dakikalık sökme istiyor.
