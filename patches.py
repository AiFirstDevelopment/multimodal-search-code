"""Draw page 200 around K7 as the model sees it: 14-pixel patches and the visual tokens they merge into.

uv run patches.py out/patches-200.png
"""

import sys

from PIL import Image, ImageDraw

PATCH = 14          # pixels on a side, in the resized page
MERGE = 2           # patches across and down in one visual token
SIZE = (672, 868)   # page 200 resized by the processor
CELL = PATCH * MERGE
SCALE = 6           # enlargement for print

# Cells shown: columns 7-11, rows 5-8. K7 is in row 6, column 9.
COLS, ROWS = range(7, 12), range(5, 9)
K7 = (6, 9)
TINTS = [(255, 214, 102), (130, 202, 255), (144, 230, 160), (255, 160, 200)]


def main(out: str) -> None:
    page = Image.open("corpus/apollo-lm/pages/n200.jpg").convert("RGB").resize(SIZE, Image.LANCZOS)
    x0, y0 = COLS[0] * CELL, ROWS[0] * CELL
    x1, y1 = (COLS[-1] + 1) * CELL, (ROWS[-1] + 1) * CELL
    crop = page.crop((x0, y0, x1, y1)).resize(((x1 - x0) * SCALE, (y1 - y0) * SCALE), Image.LANCZOS)

    # Fill the four patches of K7's visual token, one tint each, over the page.
    tint = Image.new("RGBA", crop.size, (0, 0, 0, 0))
    td = ImageDraw.Draw(tint)
    r, c = K7
    for i, (dy, dx) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        px = (c * CELL + dx * PATCH - x0) * SCALE
        py = (r * CELL + dy * PATCH - y0) * SCALE
        td.rectangle([px, py, px + PATCH * SCALE, py + PATCH * SCALE], fill=TINTS[i] + (110,))
    img = Image.alpha_composite(crop.convert("RGBA"), tint).convert("RGB")

    d = ImageDraw.Draw(img)
    w, h = img.size
    # Patch edges: thin blue.
    for x in range(0, w + 1, PATCH * SCALE):
        d.line([(x, 0), (x, h)], fill=(40, 110, 230), width=2)
    for y in range(0, h + 1, PATCH * SCALE):
        d.line([(0, y), (w, y)], fill=(40, 110, 230), width=2)
    # Cell edges: thick red.
    for x in range(0, w + 1, CELL * SCALE):
        d.line([(x, 0), (x, h)], fill=(220, 30, 30), width=6)
    for y in range(0, h + 1, CELL * SCALE):
        d.line([(0, y), (w, y)], fill=(220, 30, 30), width=6)
    img.save(out)
    print(out, img.size)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out/patches-200.png")
