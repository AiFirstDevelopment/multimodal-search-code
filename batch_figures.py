"""Draw the two batch figures for chapter 0: the rows of a batch with padding, and one patch's row of pixel_values.

uv run batch_figures.py <out-dir>
"""

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/Helvetica.ttc"
INK = (40, 40, 40)
TEXT_TOK = (255, 196, 120)      # the processor's text tokens
CELL = (120, 170, 235)          # <|image_pad|>, one per cell
PAD = (225, 225, 225)           # padding
R, G, B = (235, 120, 120), (120, 200, 130), (120, 150, 235)


def font(size):
    return ImageFont.truetype(FONT, size)


def centered(d, box, text, f, fill=INK):
    if "<|" in text:                       # tokens in a monospace font, so the bars read as bars
        f = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", f.size - 2)
    x0, y0, x1, y1 = box
    w = d.textlength(text, font=f)
    d.text(((x0 + x1 - w) / 2, (y0 + y1) / 2 - f.size * 0.6), text, font=f, fill=fill)


def batch_rows(out: Path) -> None:
    """Two of ingest.py's batches: page 200's, where every row is 755 long, and the last, where the slide is padded."""
    W, H = 1300, 800
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f, fs = font(40), font(34)
    x0, x1 = 190, 1000           # a bar is one row; padding and text are widened to be readable
    groups = [("batch 3", [("page 200", 0, 744), ("page 201", 0, 744), ("page 340", 0, 744), ("page 354", 0, 744)]),
              ("batch 11, the last", [("chart", 0, 726), ("slide", 6, 720)])]
    y = 20
    for title, rows in groups:
        d.text((20, y), title, font=f, fill=INK)
        y += 62
        for name, pad, cells in rows:
            d.text((20, y + 12), name, font=fs, fill=INK)
            segs = [(pad, PAD, f"{pad} pad")] if pad else []
            segs += [(4, TEXT_TOK, "4"), (cells, CELL, f"{cells} <|image_pad|>"), (7, TEXT_TOK, "7")]
            fixed = sum(120 if c == PAD else 60 for _, c, _ in segs if c != CELL)
            x = x0
            for n, color, label in segs:
                w = 120 if color == PAD else 60 if color == TEXT_TOK else (x1 - x0) - fixed
                d.rectangle([x, y, x + w, y + 64], fill=color, outline=INK, width=2)
                centered(d, (x, y, x + w, y + 64), label, fs)
                x += w
            mask = f"0×{pad}, 1×{11 + cells}" if pad else f"1×{11 + cells}"
            d.text((x1 + 25, y + 12), mask, font=fs, fill=INK)
            y += 84
        y += 22
    d.text((x1 + 25, 20), "mask", font=f, fill=INK)
    ky = H - 56
    for j, (color, label) in enumerate([(TEXT_TOK, "added text"), (CELL, "one per cell"), (PAD, "padding")]):
        kx = 20 + j * 420
        d.rectangle([kx, ky, kx + 40, ky + 40], fill=color, outline=INK, width=2)
        d.text((kx + 55, ky + 2), label, font=fs, fill=INK)
    img.save(out)


def patch_row(out: Path) -> None:
    """How pixel_values is laid out: the row order of patches, and the 1,176 numbers in one row."""
    W, H = 1300, 820
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f, fs = font(40), font(34)

    # Top: the top-left corner of the patch grid, 3 cells across and 2 down, each patch labelled with its row number.
    d.text((20, 15), "row of pixel_values for each patch (top-left corner)", font=f, fill=INK)
    P, gx, gy = 95, 20, 80
    for cr in range(2):
        for cc in range(3):
            first = (cr * 24 + cc) * 4                      # 24 cells across, 4 patches a cell
            for k, (dr, dc) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
                x = gx + (cc * 2 + dc) * P
                y = gy + (cr * 2 + dr) * P
                d.rectangle([x, y, x + P, y + P], fill=CELL if (cr + cc) % 2 == 0 else (200, 222, 250),
                            outline=(60, 110, 200), width=2)
                centered(d, (x, y, x + P, y + P), str(first + k), f)
            x, y = gx + cc * 2 * P, gy + cr * 2 * P
            d.rectangle([x, y, x + 2 * P, y + 2 * P], outline=(210, 30, 30), width=6)
    tx = gx + 6 * P + 40
    for k, line in enumerate(["red square: one cell;", "its 4 patches are", "4 consecutive rows", "",
                              "the next row of cells", "starts at row 96", "(24 cells × 4)"]):
        d.text((tx, gy + 10 + k * 50), line, font=fs, fill=INK)

    # Bottom: one row, 1,176 numbers, in the order the processor writes them.
    y = 560
    d.text((20, y - 60), "one row: 1,176 numbers", font=f, fill=INK)
    runs = [("red", "1", R), ("red", "2", R), ("green", "1", G), ("green", "2", G), ("blue", "1", B), ("blue", "2", B)]
    x, w = 20, 210
    for color_name, frame, color in runs:
        d.rectangle([x, y, x + w, y + 120], fill=color, outline=INK, width=2)
        centered(d, (x, y + 5, x + w, y + 60), f"196 {color_name}", fs)
        centered(d, (x, y + 60, x + w, y + 115), f"frame {frame}", fs)
        x += w
    d.line([(20, y + 160), (20 + 6 * w, y + 160)], fill=INK, width=3)
    for xe in (20, 20 + 6 * w):
        d.line([(xe, y + 145), (xe, y + 175)], fill=INK, width=3)
    centered(d, (20, y + 180, 20 + 6 * w, y + 240), "196 pixels × 3 colors × 2 frames", f)
    img.save(out)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
    out.mkdir(parents=True, exist_ok=True)
    batch_rows(out / "ch00-batch-rows.png")
    patch_row(out / "ch00-patch-row.png")
    print(out)
