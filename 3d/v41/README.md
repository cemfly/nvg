# NVG v4.1

Kafaya ya da kaska takılan iki tüplü dijital gece görüş gözlüğü. Baskı: Bambu Lab A1, 0.4 nozzle, PLA Metal + TPU 95A.

**Önce `docs/v41_RAPOR.md`'yi oku.** Basmadan önce 6 ölçü alınacak: `docs/v41_OLCUM_LISTESI.md`.

| Klasör | İçinde |
|---|---|
| `bambu/` | Üç hazır baskı projesi (PLA Metal, TPU, PETG iç şasi) ve tabla görselleri |
| `docs/v41_RAPOR.md` | Ne istendi, ne oldu, ne tutmadı |
| `docs/v41_BASKI_KILAVUZU_A1.md` | Tabla sırası, süre, ayarlar |
| `docs/v41_OLCUM_LISTESI.md` | Basmadan önce alınacak ölçüler, kask seçimi, kuponlar |
| `docs/v41_MALZEME_VE_KABLO.md` | Alınacaklar, vidalar, pinler, kablo boyları |
| `docs/v41_MONTAJ_KILAVUZU.pdf` | Resimli montaj, son sayfada 1:1 şerit katlama şablonu |
| `docs/v41_KARARLAR.md` | Tasarım kararları ve nedenleri |
| `../../docs/gorsel/` | Görseller, SolidWorks montajından |
| `NVG41_3B_goruntuleyici.html` | Çift tıkla, tarayıcıda 3B bak: parçalara ayır, kaldır, kaska tak |
| `stl/` | Tek tek parçalar, `kask/` ve `kuponlar/` alt klasörleriyle |
| `cad/` | Üreten Python kodu. Ölçüler `cad/p41.py`'de |
| `cad/solidworks/` | Bütün parçaları SolidWorks'te tek montajda toplayan makro |

**Parça kodları:** T tüp, B köprü, C çatal ve alın plakası, R arka modül, K kask, D deneme kuponu.

**Bir ölçü değişirse:** `cad/p41.py`'de sayıyı değiştir, sonra
```
cd cad
V41_FINE=0.5 python3 export.py      # STL
python3 bambu.py <BambuStudio kaynak klasörü>/resources/profiles/BBL      # baskı projeleri
bash run_checks.sh                  # çakışma, takma yolu, tutunma, baskı
```
Gerekenler: Python 3, `numpy scipy numba trimesh manifold3d opencv-python scikit-image pillow` (render için `mitsuba`).

STEP yok, biçimler yazılımla üretildi.
