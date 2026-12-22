# nvg/: Pi'de çalışan program

## Akış

`nvg_v03.py` → `app.py` ana döngü → `camera.FrameSource` → işleme → `display.DisplayWriter` (ayrı iş parçacığı).

İşleme iki yoldan biri:
- **0.6** (`raw=1 core=1`): `track` (kafa hareketini piksel altında izler) → `core` (hareket kapılı hafıza) → `net` (60 bin parametreli ağ, isteğe bağlı) → `tone`.
- **0.5 ve öncesi** (`pipeline.Processor`): klasik modlar, `ai`, `memory` + NCS2.

`core.py` ve `tone.py` referanstır, `core.c` + `fast.py` aynı işin hızlısıdır. İkisinin eşitliği testte. Birini değiştirince öbürünü de değiştir.

Yedek sırası: ağ → ağsız çekirdek → klasik modlar → ISP karesi. `core.c` derlenemezse numpy yolu çalışır, yavaştır.

Yanında duranlar, hepsi varsayılan kapalı: `measure` (ölçüm), `controls` + `crown` + `battery` + `power` + `pwm` (v4.1'in kumandası), `channel` (ikinci göz ayrı süreç), `calib` (1:1 ve hiza).

## Ayarlar

Hepsi `config.py`'de. `--set ad=deger` ya da `NVG_<AD>` ile değişir. `raw`, `core`, `memory` ve `ai` kodda kapalıdır; açılış satırı açar.

## Pinler (fiziksel)

| | VCC | GND | DIN | CLK | CS | DC | RST | BL |
|---|---|---|---|---|---|---|---|---|
| Sağ ekran, SPI0, bugünkü kod | 1 | 6 (v4.1'de 25) | 19 | 23 | 24 | 22 (GPIO25) | 13 (GPIO27) | 12 (GPIO18) |
| Sol ekran, SPI1, `channel=sol` | 17 | 20 | 38 | 40 | 11 (GPIO17) | 16 (GPIO23) | 18 (GPIO24) | 33 (GPIO13) |

Taç: A = GPIO5, B = GPIO6, basma = GPIO26. IR sürücü = GPIO12. Pil kartı: pin 3 ve 5 (I2C). SPI1 için `dtoverlay=spi1-1cs,cs0_pin=17`.

## Pi 5'e geçerken

- **Ham pikseller sola dayalı gelir** (Pi 4'ün 16 katı). `raw.py` biçimden anlayıp 4 bit kaydırır, hizası beklenenden farklı kareyi göstermez. Sahte kareyle testte, gerçek Pi 5'te denenmedi.
- `raw.DARK`, `models/karanlik.npz` ve gürültü sabitleri tek bir HQ kamerayla Pi 4'te ölçüldü. Yeni kart ve ikinci kamera için yeniden ölç.
- Hiçbir süre Pi 5'te ölçülmedi.

## v4.1

Taç, IR, güvenli kapatma, pil, donanım PWM'i, hiza ve ikinci göz yazıldı, sahte parçayla testte. Nasıl açıldığı ve gerçek parçada neye bakılacağı [docs/V41_YAZILIM.md](../docs/V41_YAZILIM.md)'de. Kamera orada baş aşağı takılı: `hflip=1 vflip=1`.

Yazılmayanlar: gece / dron modu (taca kısa basmak şimdilik pili gösterir), iki gözün tonunu eşitlemek (ton eğrisi ortak değil), salt okunur kök dosya sistemi.

## Kamera ve ham veri

- Mod 2028×1520, 12 bit, 2×2 birleştirilmiş. Ham yol ortadaki 1440×1440'ı 6×6 toplar: 240×240, görüş 40,8°. ISP yolu 1520'yi kırpar: 43°.
- `fps` varsayılanı 20, en çok 40. 30 ve 40 Pi'de ölçülmedi. 40'ın üstünde kamera 2028×1080 moduna geçer, görüş 28°'ye düşer ve görüntü 1,6 kat büyür; ayar buna izin vermez.
- v4.1'in ekranı 44° gösterir, yani görüntü 1:1 değil, hesaba göre 1,09 kat büyüktür. Ölçmek için `tools/olcek.py`, göz merceğinin odağı ona göre seçilecek.
- Siyah seviye 256,8 DN (22× kazanç). Sabit desen 0,13 DN.
- Otomatik pozlama tablosu `make_tuning()`: karanlıkta önce 66 ms'ye uzar, sonra kazanç 22,26'ya çıkar. Pozlama değişikliği görüntüye ~0,55 sn sonra yansır.
- `camera_properties["PixelArraySize"]` Trixie'de yok, kırpma `ScalerCrop`'tan hesaplanır.
- Kamera kare vermezse `cancel_all_and_flush` olmadan `stop()` sonsuza kadar bekler.

## Satır gürültüsü

Yüksek kazançta her karede değişen yatay çizgiler var. `row_fix` satırı 12 bloğa böler ve ortadaki yarısını kullanır. Bütün satırın ortalaması parlak bir ışıkta siyah bant yapar, medyanı da kaymayı görmez. İkisine de dönme.

## Ekran

- RGB565, big-endian. Yeşil 64 basamak, dither bu yüzden var.
- SPI: Pi 4'te 40 MHz istenince 35,7 çıkar, kare 26,6 ms. 50 MHz 19,2 ms, 62,5 MHz 15,6 ms (gözle doğrulanmadı).
- v4.1'de ekran telleri 465–481 mm. Bu boyda hiçbir hız denenmedi: `tools/spi_dene.py` (desen ve halka), adımları [docs/OLCUM.md](../docs/OLCUM.md)'de. 20 MHz'e inmek gerekirse tavan 22 FPS'tir.
- Arka ışık yazılım PWM'i, titreyebilir. `bl_hard=1` donanım PWM'ine geçer, `config.txt` satırı ister. Pi 5'te GPIO12, 13 ve 18 ayrı kanallardır; Pi 4'te 12 ile 18 aynı kanalı paylaşır.

## Hız (Pi 4, 1800 MHz)

Ölçmeden önce `vcgencmd get_throttled` 0x0 olmalı. Zayıf beslemede kart 600 MHz'e düşer ve her süre iki katına çıkar.

| | Kare hızı | Not |
|---|---|---|
| 0.5, hafızalı ağ + NCS2 | 15, harekette 20 | işlemci %122, 60–70 °C |
| 0.6, C çekirdeği | ölçülmedi | tahmin tek çekirdekte 30–35 ms |
| 0.6, ağ | ölçülmedi | tahmin 25–30 ms |

Ölçmek: `pi_06.ps1 -Adim olcum`. `measure=60` 60 saniye boyunca kare hızını, gecikmenin %95 ve %99'unu, kayıp kareyi, aşama sürelerini, işlemciyi, belleği ve ısıyı yazar.

- numpy'nin `@` çarpımı Pi'de yavaştır, sıcak döngüde kullanma.
- onnxruntime'da `allow_spinning` kapalı kalsın: açıkken işlemci yükü iki katına çıkıyor.

## Test

`tests/` PC'de kamerasız ve ekransız koşar. Pi'ye özgü her şey (picamera2, spidev, gpiozero) `tests/sahte_pi/` ile sınanır: program baştan sona açılır, sahte kameradan kare alır, sahte ekrana yazar. Yeşil test Pi'de çalıştığını göstermez.
