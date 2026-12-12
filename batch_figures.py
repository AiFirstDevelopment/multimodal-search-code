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


SPECIAL = (200, 160, 235)       # a special token: its whole name is one id
ORDINARY = (250, 225, 140)      # an ordinary piece of text from the vocabulary


def arrow_down(d, x, y0, y1):
    d.line([(x, y0), (x, y1 - 14)], fill=INK, width=3)
    d.polygon([(x - 10, y1 - 16), (x + 10, y1 - 16), (x, y1)], fill=INK)


def tokens(out: Path) -> None:
    """How the tokenizer maps text to ids: a special token's whole name is one id; ordinary text is split into pieces."""
    W, H = 1300, 740
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f, fs = font(40), font(34)
    mono = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 34)

    def box(x0, y0, x1, y1, text, color, fnt):
        d.rectangle([x0, y0, x1, y1], fill=color, outline=INK, width=2)
        w = d.textlength(text, font=fnt)
        d.text(((x0 + x1 - w) / 2, (y0 + y1) / 2 - fnt.size * 0.6), text, font=fnt, fill=INK)

    # Left: one special token.
    d.text((20, 20), "a special token", font=f, fill=INK)
    box(20, 90, 400, 170, "<|im_start|>", SPECIAL, mono)
    arrow_down(d, 210, 230, 300)
    box(110, 300, 310, 380, "151644", SPECIAL, fs)
    d.text((20, 395), "1 id", font=fs, fill=INK)

    # Right: ordinary text, split into pieces, each with its id.
    d.text((560, 20), "ordinary text", font=f, fill=INK)
    pieces = [("␣the", "279", 170), ("␣image", "2168", 230), (".", "13", 110)]
    x = 560
    for text, tid, w in pieces:
        box(x, 90, x + w, 170, text, ORDINARY, mono)
        arrow_down(d, x + w // 2, 230, 300)
        box(x + 10, 300, x + w - 10, 380, tid, ORDINARY, fs)
        x += w + 30
    d.text((560, 185), "3 pieces (␣ is the leading space)", font=fs, fill=INK)
    d.text((560, 395), "3 ids", font=fs, fill=INK)

    # Bottom: the vocabulary, ordinary pieces first, the 14 special tokens at the end (widened to be visible).
    d.text((20, 480), "the vocabulary: 151,657 ids", font=f, fill=INK)
    bx0, bsplit, bx1, by = 20, 1060, 1280, 560
    d.rectangle([bx0, by, bsplit, by + 70], fill=ORDINARY, outline=INK, width=2)
    d.rectangle([bsplit, by, bx1, by + 70], fill=SPECIAL, outline=INK, width=2)
    centered(d, (bx0, by, bsplit, by + 70), "151,643 ordinary pieces", fs)
    centered(d, (bsplit, by, bx1, by + 70), "14 special", fs)
    d.text((bx0, by + 85), "id 0", font=fs, fill=INK)
    w = d.textlength("151,642", font=fs)
    d.text((bsplit - w - 10, by + 85), "151,642", font=fs, fill=INK)
    w = d.textlength("151,643–151,656", font=fs)
    d.text((bx1 - w, by + 130), "151,643–151,656", font=fs, fill=INK)
    img.save(out)


def mixed_input(out: Path, page: Path) -> None:
    """One page's input: the words and markers as token ids, the image as pixel numbers, joined at the placeholders."""
    W, H = 1300, 1080
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f, fs = font(40), font(32)
    mono = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 28)

    def box(x0, y0, x1, y1, text, color, fnt=fs):
        d.rectangle([x0, y0, x1, y1], fill=color, outline=INK, width=2)
        lines = text.split("\n")
        for k, line in enumerate(lines):
            w = d.textlength(line, font=fnt)
            yy = (y0 + y1) / 2 - fnt.size * 0.6 + (k - (len(lines) - 1) / 2) * fnt.size * 1.2
            d.text(((x0 + x1 - w) / 2, yy), line, font=fnt, fill=INK)

    def arrow(x0, y0, x1, y1):
        d.line([(x0, y0), (x1, y1)], fill=INK, width=3)
        if x0 == x1:
            s = 1 if y1 > y0 else -1
            d.polygon([(x1 - 10, y1 - 16 * s), (x1 + 10, y1 - 16 * s), (x1, y1)], fill=INK)
        else:
            d.polygon([(x1 - 16, y1 - 10), (x1 - 16, y1 + 10), (x1, y1)], fill=INK)

    # Top: the image's own path, as numbers.
    d.text((20, 20), "the image: pixel numbers", font=f, fill=INK)
    thumb = Image.open(page).convert("RGB")
    thumb = thumb.resize((180, int(180 * thumb.height / thumb.width)))
    img.paste(thumb, (20, 90))
    d.rectangle([20, 90, 200, 90 + thumb.height], outline=INK, width=2)
    d.text((20, 100 + thumb.height), "page 200", font=fs, fill=INK)
    arrow(210, 200, 290, 200)
    box(295, 140, 640, 260, "pixel_values\n2,976 rows of numbers", CELL)
    arrow(645, 200, 725, 200)
    box(730, 140, 1060, 260, "image encoder", (230, 230, 230))
    arrow(895, 265, 895, 330)
    box(730, 335, 1060, 405, "744 cell vectors", CELL)

    # Middle: input_ids, with one placeholder per cell where the cell vectors go.
    d.text((20, 440), "the words and markers: token ids (input_ids)", font=f, fill=INK)
    y = 510
    x = 20
    for text, color, w in [("<|im_start|>", SPECIAL, 220), ("user", ORDINARY, 90), ("⏎", ORDINARY, 50),
                           ("<|vision_start|>", SPECIAL, 290)]:
        box(x, y, x + w, y + 70, text, color, mono)
        x += w
    bx0, bx1 = x, 1280
    d.rectangle([bx0, y, bx1, y + 70], fill=CELL, outline=INK, width=2)
    for k in range(1, 12):
        xx = bx0 + k * (bx1 - bx0) / 12
        d.line([(xx, y), (xx, y + 70)], fill=INK, width=1)
    lw = d.textlength("<|image_pad|> × 744", font=mono)
    d.rectangle([(bx0 + bx1 - lw) / 2 - 10, y + 15, (bx0 + bx1 + lw) / 2 + 10, y + 55], fill=CELL)
    d.text(((bx0 + bx1 - lw) / 2, y + 18), "<|image_pad|> × 744", font=mono, fill=INK)
    arrow(895, 410, 895, y - 4)
    y2 = y + 110
    x = 20
    for text, color, w in [("<|vision_end|>", SPECIAL, 260), ("Describe", ORDINARY, 160), ("␣the", ORDINARY, 100),
                           ("␣image", ORDINARY, 130), (".", ORDINARY, 45), ("<|im_end|>", SPECIAL, 200),
                           ("<|endoftext|>", SPECIAL, 245)]:
        box(x, y2, x + w, y2 + 70, text, color, mono)
        x += w
    d.text((20, y2 + 85), "one row of 755 ids, wrapped here to fit", font=fs, fill=INK)

    # Bottom: what the model does with the two.
    y3 = y2 + 160
    d.text((20, y3), "inside the model", font=f, fill=INK)
    d.text((20, y3 + 65), "1. each word or marker id is swapped for its token vector", font=fs, fill=INK)
    d.text((20, y3 + 115), "2. each", font=fs, fill=INK)
    x = 20 + d.textlength("2. each ", font=fs)
    d.text((x, y3 + 118), "<|image_pad|>", font=mono, fill=INK)
    x += d.textlength("<|image_pad|> ", font=mono)
    d.text((x, y3 + 115), "is swapped for the next cell vector", font=fs, fill=INK)
    d.text((20, y3 + 165), "3. the 755 vectors, in this order, go to the language model", font=fs, fill=INK)

    ky = H - 56
    for j, (color, label) in enumerate([(SPECIAL, "special token"), (ORDINARY, "ordinary text"),
                                        (CELL, "image")]):
        kx = 20 + j * 420
        d.rectangle([kx, ky, kx + 40, ky + 40], fill=color, outline=INK, width=2)
        d.text((kx + 55, ky + 2), label, font=fs, fill=INK)
    img.save(out)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
    out.mkdir(parents=True, exist_ok=True)
    tokens(out / "ch00-tokens.png")
    mixed_input(out / "ch00-mixed-input.png", Path(__file__).parent / "corpus/apollo-lm/pages/n200.jpg")
    batch_rows(out / "ch00-batch-rows.png")
    patch_row(out / "ch00-patch-row.png")
    print(out)
