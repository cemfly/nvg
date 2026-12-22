#!/usr/bin/env python3
"""Goruntu gercek boyda mi (1:1)? Elle olculen dort sayidan hesaplar. Adim adim: docs/V41_YAZILIM.md

  python tools/olcek.py --kamera <piksel> <boy_m> <uzaklik_m>  --goz <cizgi_arasi> <duvarda_m> <uzaklik_m>

--kamera: boyu bilinen bir cisim (kapi, cetvel) ekranda kac piksel; onizlemede (http://RDM.local:8000) olc
--goz:    --set guide=200 ile ekrandaki cizgilerin duvarda dustugu iki noktanin arasi
Yalniz biri verilirse oburunun yazili degeri kullanilir. Cisim goruntunun ortasinda olsun: kenarda lens biraz bukuyor.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nvg import calib  # noqa: E402


def text(r, measured):
    out = [f"kamera: gorus {r['kamera_gorus']:.1f} derece, 1 ekran pikseli {r['dakika_piksel']:.1f} yay dakikasi" + ("" if measured[0] else "   (olculmedi, yazili deger)"),
           f"goz merceginin ardinda ekran: {r['goz_gorus']:.1f} derece, mercegin odagi ~{r['simdiki_odak_mm']:.1f} mm" + ("" if measured[1] else "   (olculmedi, v4.1 cizimindeki 44 derece)"),
           f"buyutme: {r['buyutme']:.3f} kat"]
    if abs(r["buyutme"] - 1) < .02:
        return "\n".join(out + ["%2'nin icinde: ayar gerekmez"])
    out.append(f"1:1 icin yollar (yalniz biri): odagi ~{r['mercek_odagi_mm']:.1f} mm olan goz mercegi"
               + (f", ya da goruntuyu {r['ekran_pikseli']:.0f} piksele kucultmek (cevresi siyah kalir)" if r["buyutme"] > 1 else "")
               + (f", ya da ham pencereyi {r['pencere']:.0f} piksele {'buyutmek' if r['buyutme'] > 1 else 'daraltmak'}" if r["pencere_sigar"] else
                  f". Pencereyi buyutmek yetmez: {r['pencere']:.0f} piksel ister, sensorde {calib.SENSOR} var"))
    return "\n".join(out)


def main(args=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--kamera", "--goz"):
        p.add_argument(name, nargs=3, type=float, metavar=("PIKSEL", "BOY", "UZAKLIK"))
    a = p.parse_args(args)
    if not (a.kamera or a.goz):
        p.print_help()
        return 1
    cam = calib.focal_px(*a.kamera) if a.kamera else calib.nominal()
    eye = calib.focal_px(*a.goz) if a.goz else calib.focal_px(calib.SIZE, 2 * 0.40403, 1)      # tan(22 derece)
    print(text(calib.report(cam, eye), (a.kamera, a.goz)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
