# Durum

Son güncelleme: 23 Aralık 2026. Bu dosya günlük değildir: değişen satır düzeltilir, alta yeni kayıt eklenmez.

## Bugün gerçekten çalışan

Masada: Pi 4B + HQ kamera + 6 mm lens + yuvarlak ekran, yazılım 0.5, 15 FPS. Karanlık odada (lux 0,1) denendi.

**Kafaya takılı çalışan bir cihaz henüz yok.** Dış mekânda gece testi ve 50 cm kabloyla deneme yapılmadı. 0.6 ve v4.1 için yazılan hiçbir şey gerçek donanımda çalıştırılmadı.

## Yazılım

| Sürüm | Kanıt |
|---|---|
| **0.6** (geçerli, `raw=1 core=1`) | PC'de: testler, gerçek ham kayıtlarla sınav, sahte kamera ve ekranla baştan sona çalıştırma. Pi'de hiç çalışmadı |
| 0.5 | Pi 4'te, gözle. Kodu hâlâ burada, 0.6 kapalıyken çalışan odur |

0.6'nın 0.5'e göre PC'deki sonucu [görüntü kalitesi](inceleme/2026-12-22-goruntu-kalitesi.md) belgesinde. Zayıf kaldığı yer: kafa saniyede 100°'den hızlı dönünce 2–3 kare kayboluyor.

v4.1'in tacı, güvenli kapatması, pili, IR'ı, donanım PWM'i, hizası ve ikinci gözü yazıldı, varsayılan kapalı, yalnız sahte parçayla sınandı ([V41_YAZILIM.md](V41_YAZILIM.md)).

## Gövde

v4.1'in çizimi, baskı projeleri ve kılavuzu hazır (`3d/v41`). Basılmadı, gerçek kaskta denenmedi. 3 baskı projesi, 14 tabla. Önce altı ölçü alınacak.

## Sıradaki iş

1. **0.6'yı Pi 4'te ölç.** [OLCUM.md](OLCUM.md), 1–8. adımlar. En kısası: `olc`, `olcum`, `olcum05`, `kayit` (~5 dakika).
2. **50 cm denemesi.** Aynı belgede. Gereken: 500 mm 15–15 pin kamera şeridi ve ekran telini uzatmak.
3. **Altı ölçü ve kupon tablası** (2 sa 48 dk baskı).
4. **Kafada ve dış mekânda gece denemesi**, önce tek tüplü eski gövdeyle: ağırlık hissi, göz mesafesi, gecikme.
5. Aşağıdaki kararlar, sonra v4.1 Faz 1. Geçiş listesi OLCUM.md'nin sonunda.

## Verilecek kararlar

| Karar | Bilmen gereken |
|---|---|
| Faz 1 hangi kartla | v4.1 Pi 5'e göre çizildi, 4 GB yeter. Pi 4 ile yapmak arka modülde iki parçalık varyant ister |
| IR filtresi sökülecek mi | v4.1'in IR lambası filtre takılıyken işe yaramaz. Sökmek geri dönüşsüz, garanti biter. Önce dış mekân testi |
| Batarya 10 Ah mi 5 Ah mi | 10 Ah: iki gözle ~3 saat, 163 g. 5 Ah: ~1,5 saat, ~80 g hafif (hesap) |
| 40 FPS isteniyor mu | Varsayılan 20. Uzun ekran kablosuyla çelişebilir, 2. adım cevaplar |

## Açık noktalar

- **Yükseltici kart.** Listede 5 V 5 A yazıyor. Türkiye'de satılan ve modüle sığan TPS61088 kartı 5 V'ta 3 A veriyor. Pi 5'in gerçekten ne çektiği ölçülmeden alma.
- **Pil ölçüm kartı** (MAX17048) malzeme listesinde öneri olarak duruyor. Olmadan pil uyarı vermeden biter. Modülde yeri ayrılmadı.
- **Arka modülde ısı** ölçülmedi. PLA Metal 62 °C'de yumuşuyor.
- **İki gözün tonu** ortak değil, iki ekran farklı parlaklıkta görünebilir.
- `tools/pi_06.ps1` gerçek PowerShell'de çalıştırılmadı. Pi tarafındaki `pi_06.sh` sahte donanımla sınandı.
- Görüntü 1:1 değil, hesaba göre 1,09 kat büyük. Ölçüm yolu V41_YAZILIM.md'de.
- Web önizlemesi şifresiz. Sahada `--set preview=0`.

## Maliyet

22 Aralık 2026 fiyatlarıyla, bütün parçalar yeni alınırsa: tek göz 25.581–39.381 TL, iki göz 32.443–50.636 TL. Pi 5'i 8 GB yerine 4 GB almak bundan 4.785–9.221 TL düşürür.

## Alınmayacaklar

| Parça | Neden |
|---|---|
| Otomatik IR-CUT kameralar | güncel Pi OS'ta desteklenmiyor |
| IMX462 modüller | aynı görüş açısında şimdikinin 0,4–0,6 katı ışık topluyor |
| Yuvarlak kartlı ucuz GC9A01 ekranlar | gövdeye oturmuyor |
| Jiroskop | izleyici zaten tavanda, kazanç en çok %1 |
| 12 mm kalın hücre (1260100) | LiPo'nun şişme payı kalmıyor |
