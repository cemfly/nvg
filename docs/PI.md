# Pi'yi kullanma

Pi 4B (4 GB), Debian 13 trixie 64 bit. Kullanıcı `rdm`, adres `RDM.local`. SSH anahtarla, şifresiz. `sudo` şifre ister, o adımlar elle yapılır.

## Bağlan ve gönder

```powershell
ssh.exe rdm@RDM.local                                                   # ssh değil ssh.exe
powershell -ExecutionPolicy Bypass -File .\tools\pi_gonder.ps1          # ~/nvg   (0.5)
powershell -ExecutionPolicy Bypass -File .\tools\pi_06.ps1 -Adim olc    # ~/nvg06 (0.6), 0.5'e dokunmaz
```

`pi_06.ps1` adımları (sırası ve geçme sınırları `docs/OLCUM.md`'de):

| `-Adim` | Ne yapar |
|---|---|
| `olc` | kamerasız hız: C derleniyor mu, aşamalar kaç ms |
| `olcum`, `olcum05` | kamera ve ekranla 60 sn ölçüm, 0.6 ya da 0.5 hattıyla. Süre `-Sure 600` |
| `uzun`, `ozet`, `al` | 2 saatlik ölçüm arka planda, sonucu göster, PC'ye indir |
| `kayit` | 30 sn ham kare, PC'de 0.5 / 0.6 kıyas sayfası |
| `spi`, `halka` | ekran kablosu: gözle desen, bit hatası sayarak |
| `dene`, `geri` | 0.6'yı çalıştır, 0.5'e dön |
| `kalici` | açılışta 0.6 başlasın |

Ek ayar: `-Ek "--set core_net="` (ağsız), `-Ek "--set spi_hz=62500000"`. Şimdiye kadar hiçbiri Pi'de çalıştırılmadı; `pi_06.sh` sahte kamera ve ekranla PC'de sınandı (`tests/test_pi_uctan_uca.py`).

## Açılışta ne çalışıyor (0.5)

`rdm` crontab'ı, güç verildikten ~40 sn sonra görüntü gelir:

```
@reboot sleep 20 && /home/rdm/nvg/tools/nvg_calistir.sh --set record_sec=5 --set ai=1 --set brightness=0.5 --set raw=1 --set memory=1 --set memory_spare=models/nvg_hafiza_294.onnx >> /home/rdm/nvg.log 2>&1
```

Geri dönüş: `crontab ~/crontab_v05a1.yedek` (hafızasız 0.5), `crontab ~/crontab_v04.yedek` (0.4).

## Durdur ve başlat

```sh
touch ~/nvg_dur && pkill -f '[n]vg_v03\.py'     # durdur; dosya olmazsa 3 sn sonra yeniden açılır
~/nvg/tools/nvg_calistir.sh <ayarlar>           # başlat; nvg_dur'u kendisi siler
```

- Durdurma ile başlatmayı ayrı SSH çağrılarına koy, yoksa komut kendi kendini öldürür.
- İkinci kopya "GPIO busy" ile 3 saniyede bir çöker.
- SSH kopunca elle başlatılan program da kapanır.

## Ölçmeden önce

`vcgencmd get_throttled` 0x0 olmalı. Değilse besleme zayıftır, işlemci 1800 yerine 600 MHz çalışır. 5 V / 3 A adaptör ve kısa, kalın kablo kullan. Powerbank'le ara ara düşük voltaj görüldü.

## Önizleme ve kayıt

- Ekranın aynısı `http://RDM.local:8000`'de. Şifre yok, aynı ağdaki herkes görür. Sahada `--set preview=0`.
- `--set record_sec=5` ekran görüntüsünü ve durum satırını `~/nvg_kayit/<no>/` altına yazar. Pi'nin saati internetsiz kayar, sıra numarasına güven.

## Eğitim için ham kayıt

- `tools/ham_veri.sh kapak`: lens kapalı, ~2 dk.
- `tools/ham_veri.sh sahne 5`: 5 yer. Ekran kırmızı = taşı, yeşil = dokunma, siyah = bitti.
- Bilgisayarsız, powerbank'le: `touch ~/nvg_gezi_acilista`, yeniden başlat. Kırmızı = bırak, yeşil = kaydediyor (~1 dk), mavi = bitti. Bitirmek için `rm ~/nvg_gezi`.
- Çıktı `~/nvg_ham/<no>/`, yer başına ~330 MB. Işık değişirse ya da kamera oynarsa klasöre `GECERSIZ` yazar.

## NCS2 (yalnız 0.5 kullanır)

- Kitaplıklar `~/ncs2/lib`, OpenVINO 2022.3.2. 2022.3.0 bu çubuğu desteklemiyor.
- Hız denemesi: `LD_LIBRARY_PATH=~/ncs2/lib python3 tools/ncs2_dene.py <model.onnx>`.
- Program düzgün kapanmazsa çubuk `03e7:f63b` olarak takılı kalır, `reset_stick()` düzeltir.
