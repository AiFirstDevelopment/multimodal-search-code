"""Draw two figures for Appendix C: the two changed pages split.py embeds, and the 55 translations of page 200 with the
ones where a visual-token boundary cuts K7.

uv run appc_figures.py <out-dir>      (reads runs/appc-split-mps-1.txt; no model)
"""

import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HELV = "/System/Library/Fonts/Helvetica.ttc"
INK = (40, 40, 40)
RED = (210, 30, 30)
PAGE = Path("corpus/apollo-lm/pages/n200.jpg")
K7 = (484, 300, 495, 308)            # K7's dark pixels, inclusive (runs/appc-split-mps-1.txt, step 1)
CONTROL_PIXEL = (1100, 1400)         # split.py's one dark pixel
RUN = Path("runs/appc-split-mps-1.txt")


def font(size):
    return ImageFont.truetype(HELV, size)


def changed_pages(out: Path) -> None:
    """Around K7 as scanned and with K7 painted white, and the blank corner with split.py's one dark pixel."""
    page = Image.open(PAGE).convert("RGB")
    erased = page.copy()
    ImageDraw.Draw(erased).rectangle((K7[0] - 1, K7[1] - 1, K7[2], K7[3]), fill="white")   # as split.py paints it
    dotted = page.copy()
    dotted.putpixel(CONTROL_PIXEL, (0, 0, 0))
    half, scale = 50, 4                       # 100 x 100 pixels of the page, enlarged 4 times
    panels = [("page 200 as scanned", page, (490, 304)),
              ("K7 painted white", erased, (490, 304)),
              ("one dark pixel added", dotted, CONTROL_PIXEL)]
    W, H = 1300, 560
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    side = 2 * half * scale
    for k, (label, src, (cx, cy)) in enumerate(panels):
        x = 20 + k * (side + 30)
        y = 80
        crop = src.crop((cx - half, cy - half, cx + half, cy + half)).resize((side, side), Image.NEAREST)
        img.paste(crop, (x, y))
        d.rectangle([x, y, x + side, y + side], outline=INK, width=2)
        d.text((x, 20), label, font=font(34), fill=INK)
        if k == 2:
            # Circle the one pixel, which is a single 4 x 4 square at this size.
            px, py = x + half * scale, y + half * scale
            d.ellipse([px - 30, py - 30, px + 34, py + 34], outline=RED, width=4)
        place = "x 440–540, y 254–354" if k < 2 else "x 1,050–1,150, y 1,350–1,450"
        d.text((x, y + side + 15), place, font=font(30), fill=INK)
    img.save(out)


def moves(out: Path) -> None:
    """Each of the 55 translations as a dot, right along x and up along y, filled when a visual-token boundary cuts K7."""
    rows = []
    for line in RUN.read_text().splitlines():
        m = re.match(r"\((\d+), (-?\d+)\)\s+\d+\s+(.+?)\s{2,}", line)
        if m:
            cells = re.findall(r"(\d+): \d+", m.group(3))
            rows.append((int(m.group(1)), -int(m.group(2)), len(cells) > 1))
    assert len(rows) == 55, len(rows)
    W, H = 1000, 1000
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    ox, oy, step = 120, 880, 17               # origin of the plot; 17 px per pixel of translation
    # Axes, with ticks every 10 pixels of translation.
    d.line([(ox, oy), (ox + 48 * step + 30, oy)], fill=INK, width=3)
    d.line([(ox, oy), (ox, oy - 48 * step - 30)], fill=INK, width=3)
    for v in range(0, 49, 10):
        d.line([(ox + v * step, oy), (ox + v * step, oy + 12)], fill=INK, width=3)
        d.text((ox + v * step, oy + 18), str(v), font=font(32), fill=INK, anchor="ma")
        d.line([(ox - 12, oy - v * step), (ox, oy - v * step)], fill=INK, width=3)
        d.text((ox - 20, oy - v * step), str(v), font=font(32), fill=INK, anchor="rm")
    d.text((ox + 24 * step, oy + 70), "translated right, pixels", font=font(34), fill=INK, anchor="ma")
    d.text((ox + 30, oy - 48 * step - 30), "translated up, pixels", font=font(34), fill=INK)
    r = 9
    for x, y, cut in rows:
        cx, cy = ox + x * step, oy - y * step
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=RED if cut else "white", outline=RED if cut else INK, width=3)
    # Key.
    kx, ky = 520, 200
    d.ellipse([kx - r, ky - r, kx + r, ky + r], fill=RED, outline=RED, width=3)
    d.text((kx + 25, ky), f"K7 cut: {sum(c for *_, c in rows)} translations", font=font(34), fill=INK, anchor="lm")
    d.ellipse([kx - r, ky + 55 - r, kx + r, ky + 55 + r], fill="white", outline=INK, width=3)
    d.text((kx + 25, ky + 55), f"K7 whole: {sum(not c for *_, c in rows)} translations", font=font(34), fill=INK, anchor="lm")
    img.save(out)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
    out.mkdir(parents=True, exist_ok=True)
    changed_pages(out / "appc-changed-pages.png")
    moves(out / "appc-moves.png")
    print(out)
