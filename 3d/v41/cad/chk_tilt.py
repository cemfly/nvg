"""Alt mafsal egim araligi: catal (ve ustundeki her sey) kopruye gore PL etrafinda dondurulur.
Sert parca temasi sinirdir. Tek beklenen temas C02'nin TPU on dudagidir: 0.8 mm kalin, kopru kapaginin ustunde kayar ve
yukari egimde esner. Onun icin batma derinligi yazilir (0.8 mm'yi gecmemeli)."""
import re
import asm as A
import p41 as P
import sdfk as S
import chk_static as CS

G = r"^(catal|tapa|M4_konik|M5_genis_ic|M5x20|M3x12)"
ESNEK = {("catal_kapak", "kopru_kapak")}


def derinlik(v, a, b):
    """kesisim hacminin z yonundeki en buyuk kalinligi (mm): dudagin ne kadar yukari itildigi."""
    lo, hi = CS.bb(v)
    en = 0.0
    for z in range(1, 24):                                   # v'yi z'de yukari kaydir: kendisiyle kesisimi bittigi yer = kalinlik
        dz = z * 0.05
        if (v ^ v.translate([0, 0, dz])).volume() < 1e-4:
            en = dz
            break
        en = dz
    return min(en, hi[2] - lo[2])


SERT, EN = 0, 0.0
for ipd in (58.0, 64.0, 70.0):
    a, fx = CS.front_objs(ipd)
    br = [(k, m) for k, m in a if not re.match(G, k)]
    # ust mafsal sikiliyken cekirdek, ped ve bantlar catalla birlikte doner (kopru ve tupler sabit kabul edilir)
    fk = [(k, m) for k, m in a if re.match(G, k)] + fx
    for t in (-15, -12, -9, -6, -3, 0, 3, 6, 9, 12, 15):
        hit, esn = [], []
        for k, m in fk:
            q = S.rot_about(m, "y", t, (P.PL[0], 0, P.PL[1]))
            lo, hi = CS.bb(q)
            for k2, m2 in br:
                l2, h2 = CS.bb(m2)
                if (lo > h2).any() or (l2 > hi).any():
                    continue
                w = q ^ m2
                v = w.volume()
                if v > 0.05 and not (k.startswith("M4") or k2.startswith("M4")):
                    if (k, k2) in ESNEK:
                        esn.append(round(derinlik(w, k, k2), 2))
                    else:
                        hit.append((round(v, 1), k, k2))
        if abs(t) <= 12:
            SERT += len(hit)
            EN = max([EN] + esn)
        print(f"IPD {ipd:.0f} egim {t:+3d}: sert {len(hit)} {sorted(hit, reverse=True)[:3]}" + (f"   C02 dudagi {max(esn)} mm esner" if esn else ""))
print(f"SONUC egim: +-12 derecede sert temas {SERT}; C02'nin TPU dudagi en cok {EN:.2f} mm esner")
