# Kafaya takılan dijital gece görüş

[English](README.md)

Raspberry Pi, F1.2 lensli bir kamera ve gözün önünde duran küçük yuvarlak bir ekran. Görüntü güçlendirici tüp yok. Karanlıkta tek kare neredeyse tamamen gürültü; yazılım kareleri kafa dönerken bile üst üste oturtup topluyor ve görülür hale getiriyor. Yazılım, 3D baskı gövde ve ölçümler bu depoda.

<p align="center">
  <img src="docs/gorsel/kafada_on.jpg" width="43%" alt="v4.1 kafada, önden">
  <img src="docs/gorsel/on_unite.jpg" width="53%" alt="v4.1 ön ünite">
</p>

## Nerede

| | |
|---|---|
| **Çalışıyor** | Masada: Pi 4, HQ kamera, 6 mm F1.2 lens, 1,28" ekran. Sürüm 0.5, karanlık odada saniyede 15 kare |
| **PC'de ölçüldü** | Sürüm 0.6, aynı kameranın ham kayıtlarıyla. Pi'de henüz çalışmadı |
| **Çizildi** | v4.1 gövde: iki tüp, kafa bandı, kask bağlantısı. Henüz basılmadı |
| **Denenmedi** | Kafada kullanım, dış mekân, 50 cm kablo |

Ayrıntısı: [docs/DURUM.md](docs/DURUM.md)

## Görüntü

![Tek kare, sürüm 0.5 ve sürüm 0.6](docs/gorsel/goruntu.jpg)

Sahne ve gürültü gerçek ham kayıt. Kafa hareketi ve yürüyen kişi benzetim, iki sürüm aynı kareleri görsün diye. Nasıl ölçüldüğü ve hâlâ zayıf olduğu yerler: [görüntü kalitesi](docs/inceleme/2026-12-22-goruntu-kalitesi.md).

Benzetimsiz bir kare, Pi 4'te çalışan 0.5'in ekranından (240×240):

<img src="docs/inceleme/v05_hafiza_pi.jpg" width="240" alt="Pi 4'ün ekranındaki kare">

Bir kare ekrana şu yoldan geliyor:

```mermaid
flowchart LR
    A["Kamera<br/>12 bit ham"] --> B["6×6 topla<br/>240×240"] --> C["İzleyici"] --> D["Hafıza"] --> E["Küçük ağ<br/>isteğe bağlı"] --> F["Ton"] --> G["Ekran"]
```

- **İzleyici** kafanın ne kadar döndüğünü ölçer (hata çoğu sahnede bir pikselin altında), yeni kareyi eskilerin üstüne oturtur. Kafa dönerken de duran şeyler birikmeye devam eder.
- **Hafıza** hareket eden yerde eskiyi bırakır, yürüyen insan silinmesin ve arkasında iz kalmasın diye. Görüntüyü "temiz" göstermenin en kolay yolu insanı silmektir; sınav bu yüzden yürüyen kişiyi ayrıca ölçer.
- **Ton** parlak lambayla karanlık köşeyi aynı ekrana sığdırır.
- Her parçanın bir altında yedeği var, görüntü donmasın diye: ağ takılırsa ağsız çekirdek, o da olmazsa klasik mod.

## Gövde

| | | |
|---|---|---|
| ![](docs/gorsel/kafada_yan.jpg) | ![](docs/gorsel/kafada_arka.jpg) | ![](docs/gorsel/goz_tarafi.jpg) |
| Yandan | Arkada kart ve pil, öndeki ağırlığı dengeler | Göz tarafı |
| ![](docs/gorsel/tup_ici.jpg) | ![](docs/gorsel/tup_patlak.jpg) | ![](docs/gorsel/arka_ici.jpg) |
| Tüpün içi: lens, kamera, ekran, göz merceği | Aynı tüp, parça parça | Arka modül: solda Pi 5, sağda pil ve güç kartları |

- Ayna simetrik iki tüp, göz arası 58–70 mm. İlk aşamada tek tüple başlıyor.
- Aynı alın plakası kafa bandına da kaska da takılıyor, kaskı delmiyor.
- Hiçbir kablo delikten geçmiyor: kanala yatıyor, üstüne kapak kapanıyor.
- Bambu Lab A1 için hazır üç baskı projesi `3d/v41/bambu` içinde.
- Hesaba göre iki tüple yaklaşık 940 g, tek tüple 770 g. Hafif değil.

## Donanım

| | Masadaki | v4.1 |
|---|---|---|
| Kart | Raspberry Pi 4B | Raspberry Pi 5 |
| Kamera | HQ (IMX477), 6 mm F1.2 CS lens | aynısı, göz başına bir |
| Ekran | Waveshare 1,28" 240×240, SPI | aynısı, göz başına bir |
| Göz merceği | 34 mm | 34 mm |
| Güç | 5 V adaptör | 10 Ah LiPo, arka modülde |
| Kumanda | yok | döner taç: parlaklık, pil, IR, kapatma |

v4.1'in tek gözü, bütün parçalar yeni alınırsa yaklaşık 25.600–39.400 TL (Aralık 2026). Parçalar ve kablolama: [3d/v41/docs/v41_MALZEME_VE_KABLO.md](3d/v41/docs/v41_MALZEME_VE_KABLO.md).

## Çalıştırmak

Testler kamera ve ekran istemez:

```sh
pip install numpy pillow onnxruntime pytest
python -m pytest tests -q
```

Pi'ye kurmak [docs/PI.md](docs/PI.md), ölçmek [docs/OLCUM.md](docs/OLCUM.md), v4.1'in kumandası ve ikinci gözü [docs/V41_YAZILIM.md](docs/V41_YAZILIM.md).

| Klasör | |
|---|---|
| `nvg/` | Pi'de çalışan program, `nvg_v03.py` ile açılır |
| `ai/` | ağın eğitimi ve görüntü sınavı |
| `tools/` | Pi'ye gönderme, ölçüm, ekran kablosu denemesi, sürüm kıyası |
| `3d/v41/` | gövde: çizen kod, STL'ler, baskı projeleri, montaj kılavuzu |
| `docs/` | durum, ölçüm, tasarım notları |

## Yapmadan önce

- Deney cihazı. Araç, motor ya da bisiklet kullanırken, tırmanırken takma: görüntü gecikir, pil bitince kararır.
- Yalnız görüş aracıdır, silaha bağlanmaz.
- IR lambası, kameranın içindeki IR filtresi sökülmeden işe yaramaz. Sökmek geri dönüşsüzdür.

İlk gövde (v1, bu depoda yok) aRych'in [Modular Digital Night Vision](https://www.thingiverse.com/thing:5221673) modelinden (CC BY) uyarlanmıştı.
