"""1:1 goruntu: ekrandaki bir sey gozun gordugu aciyla ayni buyuklukte mi. Hesap burada, olcum elde (docs/V41_YAZILIM.md).

Iki sayi gerekir: kameranin bir pikseli kac derece (ekrandaki boyu bilinen bir cismin fotografindan), goz merceginin
arkasindaki ekranin bir pikseli kac derece (--set guide=N cizgileri duvara 'dusurulerek'). Oranlari buyutmedir.
"""
import math

import numpy as np

SIZE, WINDOW, SENSOR = 240, 1440, 1520         # ekran pikseli; kullanilan ham pencere; dikeyde elde olan ham piksel
F_MM, PITCH = 6.0, 0.0031                      # lensin yazili odagi, 2x2 birlestirilmis piksel (mm)
ACTIVE_MM = 32.4                               # Waveshare 1.28" gorunen cap


def angle(size, distance):
    """size boyundaki seyin distance uzaktan gorunen acisi (derece); ayni birim"""
    if size <= 0 or distance <= 0:
        raise ValueError("boy ve uzaklik sifirdan buyuk olmali")
    return math.degrees(2 * math.atan(size / 2 / distance))


def focal_px(px, size, distance):
    """odak, ekran pikseli cinsinden: merkeze ortali px piksel <-> size / distance"""
    if not 0 < px <= SIZE:
        raise ValueError(f"piksel 1..{SIZE} olmali")
    return px / 2 / math.tan(math.radians(angle(size, distance)) / 2)


def nominal():
    """yazili degerlerden kameranin odagi (ekran pikseli): 6 mm lens, 1440 ham piksel -> 240"""
    return F_MM / PITCH / (WINDOW / SIZE)


def report(camera, eye):
    """camera, eye: focal_px sonuclari. Doner: sozluk. buyutme > 1: goruntu gercekten buyuk"""
    fov = lambda f, px=SIZE: math.degrees(2 * math.atan(px / 2 / f))                     # noqa: E731
    mag = camera / eye
    need = WINDOW * mag                                                                  # 1:1 icin ham pencere
    return {"kamera_gorus": fov(camera), "goz_gorus": fov(eye), "buyutme": mag, "dakika_piksel": 60 * math.degrees(1 / camera),
            "pencere": need, "pencere_sigar": need <= SENSOR, "ekran_pikseli": min(SIZE, SIZE / mag),
            "mercek_odagi_mm": ACTIVE_MM / 2 / math.tan(math.radians(fov(camera)) / 2), "simdiki_odak_mm": ACTIVE_MM / SIZE * eye}


def offset(px_x, px_y):
    """iki gozdeki ayni uzak nokta arasindaki kayma (sol - sag, ekran pikseli) -> sol gozun dx, dy ayari ve sigar mi"""
    dx, dy = round(px_x), round(px_y)
    return dx, dy, abs(dx) <= 49 and abs(dy) <= 6


def guide(frame, px, color=0xFFFF):
    """olcum cizgileri: px arali iki dikey cizgi ve ortada arti; kare yerinde degisir"""
    a, b, m = SIZE // 2 - px // 2, SIZE // 2 - px // 2 + px, SIZE // 2
    for x in (a, b):
        frame[60:180, min(max(x, 0), SIZE - 1)] = color
    frame[m, m - 8:m + 9] = color
    frame[m - 8:m + 9, m] = color
    return frame


def shift_map(dark, dx, dy):
    """ortadaki pencere icin olculmus sabit desen haritasini kaymis pencereye tasir; bilinmeyen kenar 0"""
    if not (dx or dy):
        return dark
    n, out = dark.shape[0], np.zeros_like(dark)
    y, x = slice(max(0, -dy), n - max(0, dy)), slice(max(0, -dx), n - max(0, dx))
    out[y, x] = dark[max(0, dy):n - max(0, -dy), max(0, dx):n - max(0, -dx)]
    return out
