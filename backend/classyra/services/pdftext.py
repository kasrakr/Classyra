"""Text for PDF pages, including Persian and Arabic.

The built-in PDF fonts know Western European letters only, and PDF has no notion of joining letters or of
right-to-left order. So other text is set in Vazirmatn (SIL Open Font License, see fonts/OFL.txt), its
letters are joined here, and each line is put into display order after it has been wrapped.
"""

import unicodedata
from functools import lru_cache
from pathlib import Path

FONT = "Vazirmatn"
FONT_FILE = Path(__file__).resolve().parents[1] / "fonts" / "Vazirmatn-Regular.ttf"


@lru_cache(maxsize=1)
def _font():
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    font = TTFont(FONT, str(FONT_FILE))
    pdfmetrics.registerFont(font)
    return font


def western(text: str) -> bool:
    try:
        text.encode("cp1252")
    except UnicodeEncodeError:
        return False
    return True


def right_to_left(text: str) -> bool:
    """Whether the first letter with a direction of its own reads right to left."""
    for char in text:
        kind = unicodedata.bidirectional(char)
        if kind in ("R", "AL"):
            return True
        if kind == "L":
            return False
    return False


def shown(line: str, rtl: bool | None = None) -> str:
    """One unwrapped line with letters joined, in the order it is drawn. Characters the font lacks become '?'."""
    import arabic_reshaper
    from bidi.algorithm import get_display

    direction = "R" if (right_to_left(line) if rtl is None else rtl) else "L"
    visual = get_display(arabic_reshaper.reshape(line), base_dir=direction)
    known = _font().face.charToGlyph
    return "".join(c if ord(c) in known else "?" for c in visual)


def lines(text: str, size: float, width: float) -> list[tuple[str, bool]]:
    """Wraps `text` to `width` points. Returns (line in display order, is right-to-left) pairs."""
    import arabic_reshaper
    from reportlab.pdfbase.pdfmetrics import stringWidth

    _font()

    def measure(value: str) -> float:
        return stringWidth(arabic_reshaper.reshape(value), FONT, size)

    result = []
    for paragraph in text.split("\n"):
        rtl = right_to_left(paragraph)
        line = ""
        for word in paragraph.split(" "):
            joined = f"{line} {word}" if line else word
            if measure(joined) <= width:
                line = joined
                continue
            if line:
                result.append((shown(line, rtl), rtl))
            line = word
            while len(line) > 1 and measure(line) > width:  # a word longer than the line, such as an ID
                cut = next(i for i in range(len(line) - 1, 0, -1) if i == 1 or measure(line[:i]) <= width)
                result.append((shown(line[:cut], rtl), rtl))
                line = line[cut:]
        result.append((shown(line, rtl), rtl))
    return result
