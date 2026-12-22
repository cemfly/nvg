# Pi 4'te ölçüm

Amaç: 0.6'nın gerçek donanımda ne yaptığını sayıyla görmek. Buradaki hiçbir sayı henüz ölçülmedi, "geçer" sütunu hedeftir.

Sökme, lehim, kesme yok. Kart, kamera ve lens ödünç, geri dönülmez bir şey yapılmayacak. Eski görüntü `~/nvg`'de aynen durur ve her adımdan sonra kendiliğinden geri açılır.

## Hazırlık

1. 5 V / 3 A adaptör, kısa kablo. Powerbank'le ölçme: düşük voltajda işlemci üçte bir hıza iner, bütün süreler yalan olur.
2. PC ile Pi aynı ağda, `ssh.exe rdm@RDM.local` şifresiz bağlanıyor.
3. Proje klasöründe PowerShell aç. Her adım aynı komut, yalnız `-Adim` değişir:

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\pi_06.ps1 -Adim olc
```

Dosyaları kendisi gönderir, sonucu `olcum\<tarih>_<adim>\` altına indirir.

## Sıra

| # | `-Adim` | Süre | Ne yaparsın | Geçer |
|---|---|---|---|---|
| 1 | `olc` | 1 dk | bekle | "C ile numpy farkı … (aynı)" ve ağlı toplam 62 ms'nin altında |
| 2 | `olcum` | 1 dk | ışık kapalı, kamera masada odaya bakıyor | aşağıdaki tablo |
| 3 | `olcum -Ek "--set core_net="` | 1 dk | aynı yer, aynı ışık (ağsız) | aşağıdaki tablo |
| 4 | `olcum05` | 1 dk | aynı yer, aynı ışık (bugünkü sürüm) | karşılaştırma için |
| 5 | `kayit` | 35 sn | ilk 10 sn kıpırdama, sonra yavaş ve hızlı dön, karşında biri yürüsün | tarayıcıda üç görüntü yan yana açılır |
| 6 | `spi` | 1 dk | ekrana bak, hangi MHz'de bozulma başlıyor yaz | 40'ta tertemiz |
| 7 | `dene`, bitince `geri` | istediğin kadar | 0.6'yı gözle kullan | aşağıda |
| 8 | `uzun`, bitince `ozet` ve `al` | 2 saat | bırak çalışsın, PC kapanabilir | aşağıdaki tablo |

2, 3 ve 4'ü arka arkaya yap: ışık değişirse kıyas bozulur.

## Geçme sınırları

| Ölçü (`ozet.txt`) | Geçer | Geçmezse |
|---|---|---|
| besleme ve ısı | `temiz (get_throttled 0x0)` | adaptörü ya da kabloyu değiştir, baştan ölç |
| işlenen FPS, karanlıkta | en az 14,5 (sensör 15 veriyor) | ağsız olanı kullan |
| kameradan alınamayan kare | en çok %1 | "işleme" satırına bak, hangi aşama uzuyor |
| ekrana yetişmeyen kare | en çok %1 | SPI hızı ya da kare hızı |
| gecikme %95, ağsız / ağlı | en çok 120 / 150 ms | önce SPI hızı, sonra ağı kapat |
| uzun: son çeyrek FPS | ilk çeyreğin en az %98'i | ısı ya da bellek |
| uzun: bellek artışı | saatte 5 MB'tan az | sızıntı var, `sistem.csv` gerekir |
| uzun: en yüksek ısı | 75 °C altı | soğutma |
| uzun: yeni kamera/voltaj satırı | 0 | şerit kablo ya da besleme |

Gecikme sayısı, kare okunmaya başladığından son pikseli ekrana yazılana kadardır. Pozlamanın ortalama yarısı (karanlıkta ~33 ms) buna eklenir, onu telefonla ölçersin.

### Telefonla gerçek gecikme

1. PC'de milisaniyeli bir kronometre aç, kamerayı ona çevir.
2. Telefonun ağır çekimiyle (240 FPS) hem kronometreyi hem küçük ekranı aynı karede çek.
3. Durdur, iki ekrandaki sayıyı çıkar. Beş ayrı anda bak, ortancasını yaz. Bir kare 4 ms'dir, kronometrenin ekranı da ~8–16 ms hata katar.

## 50 cm kablo denemesi

v4.1'de kamera ve ekran karttan ~50 cm uzakta. Bu boyda hiçbir şey denenmedi, gövdeyi basmadan önce cevabı lazım.

Gerekenler: 500 mm **15–15 pin** kamera şeridi (Pi 4 için; Pi 5'inki 22–15'tir, olmaz) ve ekranın 8 teline ~30 cm uzatma. Şerit elde yoksa bu deneme için alınacak tek parça odur, ekran kısmı onsuz da yapılır.

1. Kısa kabloyla 2. adımı bir kez daha çalıştır, `ozet.txt`'yi sakla.
2. Pi'yi kapat, ekranın 8 telini uzat, aç.
3. `-Adim spi`: desen hangi hızda bozuluyor? Kabloyu kıpırdatarak bak.
4. `-Adim halka`: telin **ekran ucunda** DIN'i (pin 19'dan gelen) breadboard'da ikinci bir tele bağla, o teli Pi'nin 21. pinine tak. Program her hızda gönderdiği bitle döneni karşılaştırır.
5. Pi'yi kapat, 500 mm şeridi tak (metal uçlar iki tarafta da doğru yöne), aç. `-Adim olcum -Sure 600`.

| Ölçü | Geçer |
|---|---|
| desen, seçilen hızda | 10 sn boyunca hiç kıpırdamıyor, kablo oynatılınca da |
| desen, bir üst hızda | yine temiz (pay) |
| halka, seçilen hızda | "temiz". Üst hızlarda bozulursa ekran da bozulur demek değildir, yol iki kat uzun |
| 10 dk kamera | alınamayan kare en çok %1, yeni kamera satırı 0 |

40 MHz bozuk, 20 MHz temizse ekran en çok 22 FPS alır: karanlıkta (15 FPS) yeter, 30 ve 40 FPS fikri düşer.

## 0.5 ile 0.6

`kayit` adımı 30 saniyelik ham kareyi alır, PC'de aynı kareleri üç hatta verir ve `kiyas.html`'i açar. Boşluk durdurur, ok tuşları kare kare gezer. Bak ve yaz:

- Yürüyen kişi üçünde de görünüyor mu, soluyor mu, arkasında iz kalıyor mu?
- Dönerken kenarlar çift ya da bulanık mı?
- Dönüş bitince kaç karede toparlıyor?
- Hareketsiz sahnede karınca, "yüzen" doku ya da gerçekte olmayan şekil var mı? (yalnız ağlıda olursa ağı kapatırız)
- Lambayı aç, kapa: kaç kare kör kalıyorsun?

Sonra `dene` ile gözünde kullan. Karanlık odada otur, kalk, yürü; elini, kapıyı, merdiveni gör.

## Sonucu nereye yaz

`olcum\` klasörü yeter. Özetler git'e girer, ağır dosyalar (`ham.npz`, `kiyas.html`, `kareler.csv`) girmez. Yanına üç satır yaz: desen kaç MHz'de bozuldu, telefonla gecikme kaç ms, 0.6'yı mı 0.5'i mi seçtin ve neden.

## Sonraki aşamaya geçiş (v4.1 Faz 1)

Hepsi tamam olmadan parça alma, gövde basma:

- [ ] geçme sınırlarının hepsi, 2 saatlik koşu dahil
- [ ] 50 cm'de ekran için bir SPI hızı ve kamera şeridi doğrulandı
- [ ] 0.6 gözle de 0.5'ten iyi, yürüyen insan hiç silinmedi
- [ ] v3 kafada denendi: ağırlık, göz mesafesi, dış mekânda gece
- [ ] v4.1'in altı ölçüsü alındı ve kupon tablası basıldı (`3d/v41/README.md`)
