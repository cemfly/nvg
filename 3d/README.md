# 3d/: gövde

Geçerli gövde [v41/](v41/README.md): iki tüp, kafa bandı ve kask bağlantısı. Henüz hiçbir parçası basılmadı. Ondan önceki çizimler (v1, v3, v4) bu depoda yok.

## Nasıl üretiliyor

Biçimler Python'da uzaklık alanlarıyla (SDF) kurulur, `manifold3d` ile katıya çevrilir. STL ve 3MF çıkar, STEP yoktur.

- Bütün ölçüler `v41/cad/p41.py`'de. Parça dosyasına sayı gömme.
- Eksenler: x öne, y sola, z yukarı, mm. Başlangıç noktası iki göz merceğinin ortası.
- `asm.py` parçaları toplar. `komp.py` satın alınan parçaların, vidaların ve pulların katıları, `cables.py` kabloların katıları.

```
cd 3d/v41/cad
V41_FINE=0.5 python3 export.py                                # STL
python3 bambu.py <BambuStudio kaynağı>/resources/profiles/BBL  # baskı projeleri
bash run_checks.sh                                            # bütün kontroller, iki çekirdekte ~20 dk
python3 solidworks/parca_cikar.py <klasör>                    # SolidWorks montajı ve görüntüler, bkz. solidworks/OKU.md
```

Bir parça değişince yalnız ilgili `chk_*.py` yetmez, `run_checks.sh`'in tamamı koşar. Beklenen: çakışma 0, takma yolu 59/59, tutunma 29/29, eğimde sert temas 0.

## Çizim kuralları

- Yazıcı Bambu Lab A1, 0.4 nozzle. Görünen parçalar PLA Metal, esnek parçalar TPU 95A, ısınan iç şasi PETG.
- PLA Metal 62 °C'de yumuşar. Sıkılığı PLA değil çelik pul ve yaylı pul taşır.
- Desteksiz açı 45°. Yük taşıyan et en az 2 mm. Tırtık dişi en az 2 mm.
- Görünen yüzde vida, destek izi ve dikiş olmaz. Mafsallar istisna.
- Tek kenar ailesi, teğet geçişler. Doku yalnız parmağın değdiği yerde: taç, topuzlar, tüplerin uç halkaları.
- Kablo delikten geçmez, kanala yatırılır.
- Kamera şeridi tek parça 500 mm. Yol kafada 450–458, kaskta 475–491 mm. Daha uzunu modüle sığmaz.
- Silah parçası ya da silaha takılan bağlantı çizilmez.

## Baskıdan önce

Altı ölçü hâlâ tahmin: göz merceğinin çapı, kenarı ve odağı, 6 mm lens, EC11, batarya hücresi ([v41_OLCUM_LISTESI.md](v41/docs/v41_OLCUM_LISTESI.md)). Sonra yalnız PLA projesinin 0. tablası basılır, kuponlar oturursa gerisine geçilir.

## Pi 4 takmak

Kart iç şasiye (R02) çakışmadan oturuyor, 30 mm fanlı soğutucuyla da. Ama iki yer dar: kabuk kapanırken USB köşesinde ~1 mm değiyor, kamera şeridi için USB kutusunun üstünde 0,75 mm kalıyor. Yani R01 ve R02'nin küçük bir varyantı gerekir. Pi 4'ün kamera soketi 15 pin, temas yönü de Pi 5'in tersidir.
