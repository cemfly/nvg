# ai/: model eğitimi ve sınav

Eğitim RTX 4070'li bir dizüstünde yapılıyor. Pi'ye yalnız `models/` altındaki dosyalar gider. Ham kayıtlar depoda yok.

| | |
|---|---|
| `~/.nvg-ai/ham/001–020` | gerçek ham kayıtlar (`tools/ham_veri.sh`) |
| `~/.nvg-ai/runs/` | eğitim çıktıları ve sınav dökümleri |

- Windows'ta C yolunu derlemek için `NVG_CC="<python> -m ziglang cc"`.
- Uzun eğitimde darboğaz işlemci: aynı anda ağır iş çalıştırma.

## Kayıtlar

- **014–019 sınav sahnesidir, asla eğitimde kullanma.**
- Eğitim: 001, 002, 003, 006, 007, 009–012.
- 013'te çekim sırasında ışık değişti, kullanma. 019'un ışığı da sabit değil.
- 020 lens kapalı kayıttır, `models/karanlik.npz` ondan çıktı.

## Sınav

```
python -m ai.exam [--json x.json] [--net model.onnx]
python -m ai.core_train --size 60 --steps N --batch 16 --init <pt> --out <klasör>
```

Kabul ölçütleri ve 0.6'nın sonucu [docs/tasarim/0.6-tek-cekirdek.md](../docs/tasarim/0.6-tek-cekirdek.md)'de. Karşılaştırma her zaman Pi'de çalışan modele göre yapılır, bir kare gecikmesi de dahil.

- Temizlik puanı tek başına yetmez. Yürüyen insan, hayalet ve yakından geçen kişi de geçmeli.
- Benzetimin sayıları ölçümden gelir. İzleyici hatası gerçeğin on katı alınınca ağ sabit kenarda bile hafızaya güvenmemeyi öğrendi.
- `--real` ile eğitilen modelde `best.pt` değil `last.pt` sınanır: doğrulama yalnız yapay sahnelerde.
- Sınav kafa hareketini ve insanları benzetir, sahne ve gürültü gerçektir. Son sözü göz söyler.

## Denendi, bırakıldı

| Ne | Neden |
|---|---|
| Hafızayı kesirli kaydırmak | her karede bulanıklaştırıyor. 0.6 gelen kareyi kaydırır |
| Gezi sahneleriyle ince ayar | karanlıkta kötüleştirdi |
| 16 ms pozlama, daha uzun hafıza | en karanlıkta kötü |
| Mercek bozulması düzeltmesi | kazanç yok |
| Okuma eğilmesini serbest ölçmek | karanlıkta %8 kötü |
| Jiroskop | izleyici zaten tavanda: gerçek hareketi bilmek puanı en çok %1 artırıyor |

Açık kalan: renk düzlemlerini sinyaline göre ağırlıklamak ortalama %6 kazandırır, yapılmadı. Uzun pozlama (`core_long_ms=133`) benzetimde ¼ ışıkta 1,6 kat kazandırıyor, gerçek kamerada denenmedi.
