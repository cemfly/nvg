"""Ekranin altinda kucuk yazi: mod ve FPS (or. "HAFIZA 15 FPS").

3x5 piksel yazi tipi, `scale` katina buyutulur; cevresinde 1 piksel siyah kenar var,
parlak sahnede de okunur. Yazi degismedikce maske yeniden hesaplanmaz, karede yalniz
iki dizin atamasi yapilir (~0.05 ms).
"""
import numpy as np

FONT = {
    " ": "000000000000000",
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111",
    "3": "111001111001111", "4": "101101111001001", "5": "111100111001111",
    "6": "111100111101111", "7": "111001001001001", "8": "111101111101111",
    "9": "111101111001111", "-": "000000111000000", "%": "101001010100101", ".": "000000000000010",
    "A": "010101111101101", "B": "110101110101110", "C": "111100100100111", "D": "110101101101110", "E": "111100110100111",
    "F": "111100110100100", "G": "111100101101111", "H": "101101111101101", "I": "111010010010111",
    "J": "001001001101010", "K": "101101110101101", "L": "100100100100111", "M": "101111111101101",
    "N": "110101101101101", "O": "010101101101010", "P": "110101110100100",
    "Q": "010101101110011", "R": "110101110101101", "S": "111100111001111", "T": "111010010010010",
    "U": "101101101101111", "V": "101101101101010", "W": "101101111111101", "X": "101101010101101", "Y": "101101010010010", "Z": "111001010100111",
}
GLYPHS = {k: np.array([int(b) for b in v], dtype=bool).reshape(5, 3) for k, v in FONT.items()}

LABEL = {"normal": "NORMAL", "ai": "YZ", "deep": "DERIN", "memory": "HAFIZA", "core": "CEKIRDEK", "net": "AG"}


def text(mode, fps):
    s = LABEL.get(mode, mode.upper())
    return s if fps is None else f"{s} {fps:.0f} FPS"


def render(s, scale=2):
    """yazinin bit maskesi (yukseklik 5*scale)"""
    cols = []
    for i, ch in enumerate(s.upper()):
        if i:
            cols.append(np.zeros((5, 1), dtype=bool))       # harf arasi
        cols.append(GLYPHS.get(ch, GLYPHS["-"]))
    m = np.concatenate(cols, axis=1) if cols else np.zeros((5, 0), dtype=bool)
    return np.kron(m, np.ones((scale, scale), dtype=bool)).astype(bool)


def page(*lines, size=240, scale=3, color=0x07E0):
    """siyah ekranda ortalanmis yazi: (size, size) >u2. Sigmayan satir kucultulur"""
    f, rows = np.zeros((size, size), ">u2"), []
    for s in lines:
        k = scale
        while k > 1 and (4 * len(s) - 1) * k > size - 40:
            k -= 1
        rows.append(render(s, k))
    y = (size - sum(r.shape[0] for r in rows) - 14 * (len(rows) - 1)) // 2
    for r in rows:
        x = (size - r.shape[1]) // 2
        f[y:y + r.shape[0], x:x + r.shape[1]][r] = color
        y += r.shape[0] + 14
    return f


class Overlay:
    """mod + FPS yazisini 565 kareye basar. bottom: yazinin alt kenarinin ekran altindan uzakligi."""

    def __init__(self, size=240, scale=2, bottom=26, color="green"):
        self.size, self.scale, self.bottom = size, scale, bottom
        self.fg = np.array(0xC618 if color == "white" else 0x07E0, dtype=">u2")   # tam yesil: goruntuden ayrilsin
        self._s = None
        self._fg = self._bg = None

    def _build(self, s):
        m = render(s, self.scale)
        h, w = m.shape
        y0 = self.size - self.bottom - h
        x0 = (self.size - w) // 2
        fg = np.zeros((self.size, self.size), dtype=bool)
        fg[y0:y0 + h, x0:x0 + w] = m
        bg = fg.copy()                                      # 1 piksel kenar
        bg[1:] |= fg[:-1]; bg[:-1] |= fg[1:]
        bg[:, 1:] |= bg[:, :-1].copy(); bg[:, :-1] |= bg[:, 1:].copy()
        bg &= ~fg
        self._s, self._fg, self._bg = s, np.nonzero(fg), np.nonzero(bg)

    def draw(self, frame, s):
        """frame: (size, size) >u2 dizisi, yerinde degisir"""
        if s != self._s:
            self._build(s)
        frame[self._bg] = 0
        frame[self._fg] = self.fg
        return frame
