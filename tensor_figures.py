"""Draw the figures for the book's Tensors chapter: a tiny example of two pages of 3 vectors of 4 numbers and a query
of 2 vectors, each operation on it, then the real shapes of page 200's batch, the model's output and its score.

uv run tensor_figures.py <out-dir>
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/Helvetica.ttc"
MONO = "/System/Library/Fonts/Menlo.ttc"
INK = (40, 40, 40)
TEXT_TOK = (255, 196, 120)      # orange: the processor's text tokens; page 1 in the tiny example
CELL = (120, 170, 235)          # blue: one per cell; page 0 in the tiny example
PAD = (225, 225, 225)           # gray
R, G, B = (235, 120, 120), (120, 200, 130), (120, 150, 235)
SPECIAL = (200, 160, 235)       # purple: the query
ORDINARY = (250, 225, 140)      # yellow: what an operation picks
LIGHT_BLUE = (200, 222, 250)
LIGHT_ORANGE = (255, 228, 190)
RED = (210, 30, 30)
W = 1300

# The tiny example: 2 pages, each 3 vectors of 4 numbers, and a query of 2 vectors of 4 numbers.
PAGES = [[[1, 1, 0, 0], [0, 0, 1, 2], [2, 0, 2, 0]],
         [[0, 1, 1, 0], [1, 0, 0, 1], [0, 2, 0, 1]]]
QUERY = [[1, 0, 2, 0], [0, 1, 0, 1]]
PAGE_COLOR = [CELL, TEXT_TOK]
PAGE_LIGHT = [LIGHT_BLUE, LIGHT_ORANGE]


def font(size):
    return ImageFont.truetype(FONT, size)


def mono(size):
    return ImageFont.truetype(MONO, size)


def text_c(d, cx, cy, text, f, fill=INK):
    """Text centered on (cx, cy)."""
    w = d.textlength(text, font=f)
    d.text((cx - w / 2, cy - f.size * 0.6), text, font=f, fill=fill)


def grid(d, x, y, values, cell, colors, f, cw=None):
    """A matrix of numbers. colors is one color or a function (r, c) -> color. Returns its right and bottom edges."""
    cw = cw or cell
    for r, row in enumerate(values):
        for c, v in enumerate(row):
            color = colors(r, c) if callable(colors) else colors
            x0, y0 = x + c * cw, y + r * cell
            d.rectangle([x0, y0, x0 + cw, y0 + cell], fill=color, outline=INK, width=2)
            text_c(d, x0 + cw / 2, y0 + cell / 2, str(v), f)
    return x + len(values[0]) * cw, y + len(values) * cell


def arrow(d, x0, y0, x1, y1, width=3):
    d.line([(x0, y0), (x1, y1)], fill=INK, width=width)
    v = np.array([x1 - x0, y1 - y0], dtype=float)
    v /= np.linalg.norm(v)
    n = np.array([-v[1], v[0]])
    tip = np.array([x1, y1])
    base = tip - 18 * v
    d.polygon([tuple(tip), tuple(base + 10 * n), tuple(base - 10 * n)], fill=INK)


def double_arrow(d, x0, y0, x1, y1, color=INK):
    d.line([(x0, y0), (x1, y1)], fill=color, width=3)
    for (ax, ay), (bx, by) in (((x0, y0), (x1, y1)), ((x1, y1), (x0, y0))):
        v = np.array([bx - ax, by - ay], dtype=float)
        v /= np.linalg.norm(v)
        n = np.array([-v[1], v[0]])
        tip = np.array([bx, by])
        base = tip - 16 * v
        d.polygon([tuple(tip), tuple(base + 9 * n), tuple(base - 9 * n)], fill=color)


def canvas(h):
    img = Image.new("RGB", (W, h), "white")
    return img, ImageDraw.Draw(img)


def ranks(out: Path) -> None:
    """A scalar, a vector, a matrix and a 3-dimensional tensor, with their shapes."""
    img, d = canvas(740)
    f, fs, fn = font(38), font(32), font(34)
    c = 60
    # Top row: scalar, vector, matrix.
    d.text((40, 20), "scalar", font=f, fill=INK)
    grid(d, 40, 100, [[7]], c, ORDINARY, fn)
    d.text((40, 300), "0 dimensions", font=fs, fill=INK)
    d.text((40, 345), "shape [ ]", font=mono(30), fill=INK)

    d.text((300, 20), "vector", font=f, fill=INK)
    grid(d, 300, 100, [QUERY[0]], c, SPECIAL, fn)
    d.text((300, 300), "1 dimension", font=fs, fill=INK)
    d.text((300, 345), "shape [4]", font=mono(30), fill=INK)

    d.text((700, 20), "matrix", font=f, fill=INK)
    grid(d, 700, 100, PAGES[0], c, CELL, fn)
    d.text((700, 300), "2 dimensions", font=fs, fill=INK)
    d.text((700, 345), "shape [3, 4]", font=mono(30), fill=INK)

    # Bottom row: the two pages together, one 3-dimensional tensor.
    d.text((40, 440), "3-dimensional tensor: two 3 × 4 matrices in one block", font=f, fill=INK)
    for p in range(2):
        x = 40 + p * 340
        grid(d, x, 520, PAGES[p], c, PAGE_COLOR[p], fn)
    d.rectangle([25, 505, 40 + 340 + 4 * c + 15, 520 + 3 * c + 15], outline=INK, width=3)
    d.text((760, 540), "3 dimensions", font=fs, fill=INK)
    d.text((760, 585), "shape [2, 3, 4]", font=mono(30), fill=INK)
    d.text((760, 640), "2 × 3 × 4 = 24 elements", font=fs, fill=INK)
    img.save(out)


def axes(out: Path) -> None:
    """The [2, 3, 4] tensor with its three axes labelled."""
    img, d = canvas(740)
    f, fs, fn = font(38), font(32), font(36)
    c = 75
    A0, A1, A2 = (200, 60, 60), (40, 130, 60), (60, 80, 200)
    xs = [190, 190 + 4 * c + 120]
    y = 150
    for p in range(2):
        text_c(d, xs[p] + 2 * c, y - 30, f"page {p}", f)
        grid(d, xs[p], y, PAGES[p], c, PAGE_COLOR[p], fn)
    # axis 0: across the pages
    double_arrow(d, xs[0] + 2 * c, 50, xs[1] + 2 * c, 50, A0)
    d.text((xs[1] + 4 * c + 40, 30), "axis 0, size 2: the page", font=fs, fill=A0)
    d.text((xs[1] + 4 * c + 40, 70), "(the batch axis)", font=fs, fill=A0)
    # axis 1: down the rows
    double_arrow(d, xs[0] - 40, y + 10, xs[0] - 40, y + 3 * c - 10, A1)
    d.text((20, y + 3 * c + 30), "axis 1, size 3: the vector", font=fs, fill=A1)
    # axis 2: along a row
    double_arrow(d, xs[1] + 10, y + 3 * c + 40, xs[1] + 4 * c - 10, y + 3 * c + 40, A2)
    d.text((xs[1] - 30, y + 3 * c + 70), "axis 2, size 4: the number", font=fs, fill=A2)
    # the shape, each size in its axis's color
    sy = 600
    d.text((20, sy), "shape", font=f, fill=INK)
    mf = mono(44)
    x = 180
    for part, color in (("[", INK), ("2", A0), (", ", INK), ("3", A1), (", ", INK), ("4", A2), ("]", INK)):
        d.text((x, sy - 4), part, font=mf, fill=color)
        x += d.textlength(part, font=mf)
    d.text((x + 40, sy + 4), "the names of the axes are the code's, not the tensor's", font=fs, fill=INK)
    img.save(out)


def indexing(out: Path) -> None:
    """Four index expressions on the [2, 3, 4] tensor, the elements each picks highlighted, and the result's shape."""
    img, d = canvas(900)
    fs, fn = font(32), font(32)
    c = 52
    cases = [("pages[1]", "[3, 4]", lambda p, r, k: p == 1),
             ("pages[1, 2]", "[4]", lambda p, r, k: p == 1 and r == 2),
             ("pages[1, 2, 3]", "[ ]   (the number 1)", lambda p, r, k: p == 1 and r == 2 and k == 3),
             ("pages[:, 0]", "[2, 4]", lambda p, r, k: r == 0)]
    for i, (expr, shape, picked) in enumerate(cases):
        ox, oy = 30 + (i % 2) * 650, 30 + (i // 2) * 440
        d.text((ox, oy), expr, font=mono(34), fill=INK)
        for p in range(2):
            x = ox + p * (4 * c + 30)
            grid(d, x, oy + 70, PAGES[p], c,
                 lambda r, k, p=p: ORDINARY if picked(p, r, k) else PAGE_LIGHT[p], fn)
            text_c(d, x + 2 * c, oy + 70 + 3 * c + 25, f"page {p}", fs)
        d.text((ox, oy + 70 + 3 * c + 65), "result shape", font=fs, fill=INK)
        d.text((ox + 210, oy + 70 + 3 * c + 65), shape, font=mono(30), fill=INK)
    img.save(out)


def reshape(out: Path) -> None:
    """12 numbers in a row, reshaped to 3 rows of 4: the same numbers in the same order."""
    img, d = canvas(620)
    f, fn = font(36), font(36)
    colors = [CELL, TEXT_TOK, G]
    c = 90
    d.text((40, 20), "torch.arange(12): shape [12]", font=f, fill=INK)
    grid(d, 40, 80, [list(range(12))], c, lambda r, k: colors[k // 4], fn, cw=c * 0.95)
    arrow(d, 300, 200, 300, 300)
    d.text((330, 225), ".reshape(3, 4)", font=mono(34), fill=INK)
    grid(d, 40, 320, [list(range(r * 4, r * 4 + 4)) for r in range(3)], c, lambda r, k: colors[r], fn)
    tx = 40 + 4 * c + 60
    for k, line in enumerate(["shape [3, 4]: the same 12 numbers,", "filled row by row:",
                              "the last axis changes fastest.", "", "No number moves or changes;",
                              "only the shape does."]):
        d.text((tx, 330 + k * 46), line, font=font(34), fill=INK)
    img.save(out)


def elementwise(out: Path) -> None:
    """pages[0] + pages[1] and pages[0] * 2, position by position."""
    img, d = canvas(640)
    f, fn = font(36), font(34)
    c = 60
    a, b = np.array(PAGES[0]), np.array(PAGES[1])
    hi = (1, 3)

    def color(base):
        return lambda r, k: ORDINARY if (r, k) == hi else base

    y = 70
    d.text((40, 15), "pages[0] + pages[1]", font=mono(34), fill=INK)
    x1, _ = grid(d, 40, y, a.tolist(), c, color(CELL), fn)
    text_c(d, x1 + 45, y + 1.5 * c, "+", font(56))
    x2, _ = grid(d, x1 + 90, y, b.tolist(), c, color(TEXT_TOK), fn)
    text_c(d, x2 + 45, y + 1.5 * c, "=", font(56))
    x3, _ = grid(d, x2 + 90, y, (a + b).tolist(), c, color(PAD), fn)
    d.text((x3 + 30, y + 40), "2 + 1 = 3", font=f, fill=INK)
    d.text((x3 + 30, y + 90), "at [1, 3]", font=f, fill=INK)

    y = 420
    d.text((40, y - 55), "pages[0] * 2", font=mono(34), fill=INK)
    x1, _ = grid(d, 40, y, a.tolist(), c, color(CELL), fn)
    text_c(d, x1 + 45, y + 1.5 * c, "×", font(56))
    grid(d, x1 + 90, y + c, [[2]], c, PAD, fn)
    text_c(d, x1 + 90 + c + 45, y + 1.5 * c, "=", font(56))
    x3, _ = grid(d, x1 + 90 + c + 90, y, (a * 2).tolist(), c, color(PAD), fn)
    d.text((x3 + 30, y + 40), "2 × 2 = 4", font=f, fill=INK)
    d.text((x3 + 30, y + 90), "at [1, 3]", font=f, fill=INK)
    img.save(out)


def broadcasting(out: Path) -> None:
    """m / lengths: a [3, 1] column stretched across a [3, 4] matrix, so each row is divided by its own length."""
    img, d = canvas(680)
    f, fs, fn = font(36), font(32), font(34)
    c = 66
    m = [[1, 1, 1, 1], [0, 0, 3, 4], [2, 0, 0, 0]]
    lengths = [[2], [5], [2]]
    y = 170
    d.text((40, 20), "m / lengths", font=mono(36), fill=INK)
    d.text((40, 75), "m: shape [3, 4]", font=fs, fill=INK)
    x1, _ = grid(d, 40, y, m, c, CELL, fn)
    text_c(d, x1 + 40, y + 1.5 * c, "÷", font(56))
    xl = x1 + 80
    d.text((xl, 75), "lengths: [3, 1]", font=fs, fill=INK)
    grid(d, xl, y, lengths, c, ORDINARY, fn)
    # the stretched copies: drawn lighter, not stored
    for k in range(1, 4):
        for r in range(3):
            x0, y0 = xl + k * c, y + r * c
            d.rectangle([x0, y0, x0 + c, y0 + c], fill=(252, 244, 215), outline=(170, 170, 170), width=2)
            text_c(d, x0 + c / 2, y0 + c / 2, str(lengths[r][0]), fn, fill=(150, 150, 150))
    text_c(d, xl + 4 * c + 40, y + 1.5 * c, "=", font(56))
    xr = xl + 4 * c + 80
    d.text((xr, 75), "result: [3, 4]", font=fs, fill=INK)
    res = [["0.5", "0.5", "0.5", "0.5"], ["0", "0", "0.6", "0.8"], ["1", "0", "0", "0"]]
    grid(d, xr, y, res, c, G, fn, cw=88)
    yb = y + 3 * c + 40
    d.text((xl, yb), "the column, repeated 4 times (no copy is made)", font=fs, fill=INK)
    # the rule, axis by axis from the right
    ry = 520
    d.text((40, ry), "sizes compared from the last axis:", font=fs, fill=INK)
    mf = mono(34)
    for k, (ax, a, b2, rr) in enumerate([(1, "4", "1", "4 (one of them is 1)"), (0, "3", "3", "3 (equal)")]):
        d.text((40, ry + 55 + k * 50), f"axis {ax}:  {a} and {b2}  ->  {rr}", font=mf, fill=INK)
    img.save(out)


def matmul(out: Path) -> None:
    """query @ pages[0].T: every query vector times every page vector, one dot product per cell of the result."""
    img, d = canvas(760)
    f, fs, fn = font(36), font(30), font(34)
    c = 64
    q, a = np.array(QUERY), np.array(PAGES[0])
    y = 210
    x = 110
    d.text((40, 20), "query @ pages[0].T", font=mono(36), fill=INK)
    # query [2, 4]
    d.text((x, y - 120), "query", font=f, fill=INK)
    d.text((x, y - 70), "[2, 4]", font=mono(30), fill=INK)
    qx1, _ = grid(d, x, y, q.tolist(), c, lambda r, k: SPECIAL if r == 0 else (230, 215, 245), fn)
    for r in range(2):
        text_c(d, x - 45, y + r * c + c / 2, f"q{r}", fs)
    text_c(d, qx1 + 40, y + c, "×", font(56))
    # pages[0].T [4, 3]: columns are the page's vectors
    ax = qx1 + 80
    d.text((ax, y - 120), "pages[0].T", font=f, fill=INK)
    d.text((ax, y - 70), "[4, 3]", font=mono(30), fill=INK)
    ax1, ay1 = grid(d, ax, y, a.T.tolist(), c, lambda r, k: CELL if k == 2 else LIGHT_BLUE, fn)
    for k in range(3):
        text_c(d, ax + k * c + c / 2, ay1 + 25, f"v{k}", fs)
    text_c(d, ax1 + 40, y + c, "=", font(56))
    # result [2, 3]
    rx = ax1 + 80
    d.text((rx, y - 120), "result", font=f, fill=INK)
    d.text((rx, y - 70), "[2, 3]", font=mono(30), fill=INK)
    grid(d, rx, y, (q @ a.T).tolist(), c, lambda r, k: ORDINARY if (r, k) == (0, 2) else PAD, fn)
    for k in range(3):
        text_c(d, rx + k * c + c / 2, y + 2 * c + 25, f"v{k}", fs)
    for r in range(2):
        text_c(d, rx + 3 * c + 40, y + r * c + c / 2, f"q{r}", fs)
    # the highlighted dot product
    ty = 560
    d.text((40, ty), "row q0, column v2:  1×2 + 0×0 + 2×2 + 0×0 = 6", font=f, fill=INK)
    d.text((40, ty + 60), "[2, 4] × [4, 3] -> [2, 3]: the inner sizes (4) must match", font=f, fill=INK)
    img.save(out)


def max_sum(out: Path) -> None:
    """The [2, 3] table of products: the highest value in each row, then their sum."""
    img, d = canvas(500)
    f, fs, fn = font(36), font(30), font(36)
    c = 80
    sims = [[1, 2, 6], [1, 2, 0]]
    y = 110
    d.text((90, y + 2 * c + 15), "[2, 3]", font=mono(32), fill=INK)
    best = [int(np.argmax(r)) for r in sims]
    x1, _ = grid(d, 90, y, sims, c, lambda r, k: ORDINARY if k == best[r] else PAD, fn)
    for r in range(2):
        text_c(d, 50, y + r * c + c / 2, f"q{r}", fs)
    arrow(d, x1 + 30, y + c, x1 + 220, y + c)
    d.text((x1 + 30, y - 70), ".max(dim=1)", font=mono(32), fill=INK)
    mx = x1 + 240
    d.text((mx, y + 2 * c + 15), "[2]", font=mono(32), fill=INK)
    grid(d, mx, y, [[6], [2]], c, ORDINARY, fn)
    for r in range(2):
        d.text((mx + c + 15, y + r * c + 22), f"at column {best[r]}", font=fs, fill=INK)
    sx = mx + c + 190
    arrow(d, sx, y + c, sx + 150, y + c)
    d.text((sx, y - 70), ".sum()", font=mono(32), fill=INK)
    grid(d, sx + 170, y + c / 2, [[8]], c, G, fn)
    d.text((sx + 170, y + 2 * c + 15), "[ ]", font=mono(32), fill=INK)
    d.text((40, 420), "each query vector keeps only its best match on the page; the sum is the page's score",
           font=font(30), fill=INK)
    img.save(out)


def batched(out: Path) -> None:
    """The query against both pages in one multiplication: [2, 4] @ [2, 4, 3] -> [2, 2, 3], then one score a page."""
    img, d = canvas(580)
    f, fs, fn = font(36), font(30), font(34)
    c = 64
    q, P = np.array(QUERY), np.array(PAGES)
    S = q @ P.transpose(0, 2, 1)
    d.text((40, 20), "query @ pages.transpose(1, 2)", font=mono(34), fill=INK)
    d.text((40, 75), "[2, 4] @ [2, 4, 3] -> [2, 2, 3]: one [2, 3] table per page", font=fs, fill=INK)
    y = 200
    for p in range(2):
        x = 60 + p * 620
        text_c(d, x + 1.5 * c, y - 35, f"page {p}", f)
        best = S[p].argmax(axis=1)
        grid(d, x, y, S[p].tolist(), c, lambda r, k, b=best, p=p: PAGE_COLOR[p] if k == b[r] else PAGE_LIGHT[p], fn)
        arrow(d, x + 3 * c + 20, y + c, x + 3 * c + 110, y + c)
        grid(d, x + 3 * c + 125, y, [[v] for v in S[p].max(axis=1)], c, ORDINARY, fn)
        arrow(d, x + 4 * c + 145, y + c, x + 4 * c + 235, y + c)
        grid(d, x + 4 * c + 250, y + c / 2, [[int(S[p].max(axis=1).sum())]], c, G, fn)
    for p in range(2):
        x = 60 + p * 620
        text_c(d, x + 3 * c + 125 + c / 2, y + 2 * c + 30, "max", font(28))
        text_c(d, x + 4 * c + 250 + c / 2, y + 2 * c + 30, "sum", font(28))
    y2 = 420
    d.text((40, y2), ".max(dim=2).values: [2, 2]    .sum(dim=1): [2]", font=mono(32), fill=INK)
    d.text((40, y2 + 80), "scores = tensor([8, 5]): page 0 scores higher", font=mono(32), fill=INK)
    img.save(out)


def bar(d, x0, y0, x1, y1, segments):
    """A horizontal bar split into (fraction, color, label) segments."""
    x = x0
    for frac, color, label in segments:
        w = (x1 - x0) * frac
        d.rectangle([x, y0, x + w, y1], fill=color, outline=INK, width=2)
        if label:
            text_c(d, x + w / 2, (y0 + y1) / 2, label, mono(26) if "<|" in label else font(28))
        x += w


def real_batch(out: Path) -> None:
    """Page 200's batch: four tensors, each with a batch axis of size 1."""
    img, d = canvas(860)
    f, fs = font(36), font(30)
    mf = mono(30)
    y = 30
    d.text((40, y), "input_ids", font=mf, fill=INK)
    d.text((300, y), "[1, 755]   token ids", font=fs, fill=INK)
    bar(d, 40, y + 50, 800, y + 110, [(0.09, TEXT_TOK, "4"), (0.80, CELL, "744 copies of <|image_pad|>"),
                                      (0.11, TEXT_TOK, "7")])
    y = 200
    d.text((40, y), "attention_mask", font=mf, fill=INK)
    d.text((340, y), "[1, 755]   755 ones", font=fs, fill=INK)
    bar(d, 40, y + 50, 800, y + 110, [(1.0, PAD, "1  1  1  1  1  1  1  1  ...  1  1  1  1")])
    y = 370
    d.text((40, y), "image_grid_thw", font=mf, fill=INK)
    d.text((340, y), "[1, 3]", font=fs, fill=INK)
    grid(d, 40, y + 50, [[1, 62, 48]], 70, ORDINARY, font(32), cw=90)
    d.text((340, y + 62), "1 frame, 62 patches down, 48 across", font=fs, fill=INK)
    # pixel_values: 2,976 rows of 1,176 numbers, drawn to scale (2.53 : 1)
    px0, py0 = 940, 80
    pw, ph = 230, int(230 * 2976 / 1176)
    if ph > 600:
        pw, ph = int(600 * 1176 / 2976), 600
    d.text((850, 20), "pixel_values", font=mf, fill=INK)
    for k in range(0, ph, 12):
        d.rectangle([px0, py0 + k, px0 + pw, py0 + min(k + 12, ph)], fill=LIGHT_BLUE if (k // 12) % 2 else CELL)
    d.rectangle([px0, py0, px0 + pw, py0 + ph], outline=INK, width=3)
    text_c(d, px0 + pw / 2, py0 + ph + 30, "[1, 2976, 1176]", fs)
    text_c(d, px0 + pw / 2, py0 + ph + 70, "1,176 numbers across", fs)
    d.text((px0 + pw + 10, py0 + ph / 2 - 60), "2,976", font=fs, fill=INK)
    d.text((px0 + pw + 10, py0 + ph / 2 - 20), "rows,", font=fs, fill=INK)
    d.text((px0 + pw + 10, py0 + ph / 2 + 20), "one a", font=fs, fill=INK)
    d.text((px0 + pw + 10, py0 + ph / 2 + 60), "patch", font=fs, fill=INK)
    d.text((40, 600), "axis 0 of every tensor: the batch, 1 page", font=f, fill=INK)
    d.text((40, 660), "a batch of 4 pages would give [4, 755], [4, 755],", font=fs, fill=INK)
    d.text((40, 700), "[4, 2976, 1176] and [4, 3]", font=fs, fill=INK)
    img.save(out)


def pixel_row(out: Path) -> None:
    """One row of pixel_values, 1,176 numbers, reshaped to [3, 2, 14, 14]: color, frame, down, across."""
    img, d = canvas(700)
    f, fs = font(36), font(30)
    d.text((40, 20), "pixel_values[0, 0]: shape [1176]", font=f, fill=INK)
    colors = [(R, "red"), (G, "green"), (B, "blue")]
    w = 200
    for i in range(6):
        col, name = colors[i // 2]
        x = 40 + i * w
        d.rectangle([x, 80, x + w, 170], fill=col, outline=INK, width=2)
        text_c(d, x + w / 2, 105, f"196 {name}", fs)
        text_c(d, x + w / 2, 145, f"frame {i % 2}", fs)
    arrow(d, 640, 190, 640, 280)
    d.text((670, 210), ".reshape(3, 2, 14, 14)", font=mono(32), fill=INK)
    # 3 colors x 2 frames of 14 x 14 squares
    s = 9
    for i in range(3):
        col, name = colors[i]
        for t in range(2):
            x0, y0 = 40 + i * 420 + t * 170, 330
            for yy in range(14):
                for xx in range(14):
                    d.rectangle([x0 + xx * s, y0 + yy * s, x0 + xx * s + s, y0 + yy * s + s], fill=col,
                                outline=(250, 250, 250))
            d.rectangle([x0, y0, x0 + 14 * s, y0 + 14 * s], outline=INK, width=2)
            text_c(d, x0 + 7 * s, y0 + 14 * s + 25, f"frame {t}", fs)
        text_c(d, 40 + i * 420 + 148, 300, name, fs)
    d.text((40, 560), "axis 0: color (3)   axis 1: frame (2)   axis 2: down (14)   axis 3: across (14)",
           font=font(32), fill=INK)
    d.text((40, 610), "3 × 2 × 14 × 14 = 1,176", font=font(32), fill=INK)
    img.save(out)


def real_output(out: Path) -> None:
    """The model's output for page 200, [1, 755, 128]: one page's vectors, the cells' slice, reshaped to the grid."""
    img, d = canvas(1000)
    f, fs = font(36), font(30)
    mf = mono(30)
    d.text((40, 20), "vectors: [755, 128]", font=mf, fill=INK)
    # the 755 x 128 matrix, drawn as a tall bar; the 11 added rows widened to be visible
    x0, y0, w, h = 60, 110, 150, 700
    ends = [0, 14, h - 18, h]
    for (a, b), col in zip([(ends[0], ends[1]), (ends[1], ends[2]), (ends[2], ends[3])], [TEXT_TOK, CELL, TEXT_TOK]):
        d.rectangle([x0, y0 + a, x0 + w, y0 + b], fill=col, outline=INK, width=2)
    yv = y0 + 14 + (157 - 4) * (h - 32) / 744
    d.rectangle([x0, yv - 3, x0 + w, yv + 3], fill=RED)
    text_c(d, x0 + w / 2, y0 + h + 30, "128 across", fs)
    d.text((x0 + w + 15, y0 - 22), "rows 0-3", font=fs, fill=INK)
    d.text((x0 + w + 15, y0 + 40), "rows 4-747:", font=fs, fill=INK)
    d.text((x0 + w + 15, y0 + 80), "the cells", font=fs, fill=INK)
    d.text((x0 + w + 15, yv - 18), "row 157", font=fs, fill=RED)
    d.text((x0 + w + 15, y0 + h - 30), "rows 748-754", font=fs, fill=INK)
    # arrow to the grid
    arrow(d, 430, 470, 610, 470)
    d.text((430, 400), "[4:748]", font=mf, fill=INK)
    d.text((430, 490), "[744, 128]", font=mf, fill=INK)
    d.text((640, 20), ".reshape(31, 24, 128)", font=mf, fill=INK)
    # grid of 31 rows x 24 columns, each square one vector of 128 numbers
    gx, gy, s = 640, 110, 22
    for r in range(31):
        for c in range(24):
            col = RED if (r, c) == (6, 9) else (CELL if (r + c) % 2 == 0 else LIGHT_BLUE)
            d.rectangle([gx + c * s, gy + r * s, gx + c * s + s, gy + r * s + s], fill=col, outline=(250, 250, 250))
    d.rectangle([gx, gy, gx + 24 * s, gy + 31 * s], outline=INK, width=3)
    text_c(d, gx + 12 * s, gy + 31 * s + 30, "24 columns", fs)
    d.text((gx + 24 * s + 12, gy + 15 * s - 20), "31", font=fs, fill=INK)
    d.text((gx + 24 * s + 12, gy + 15 * s + 20), "rows", font=fs, fill=INK)
    d.text((gx + 9 * s - 60, gy + 6 * s - 45), "grid[6, 9]", font=mono(26), fill=RED)
    d.text((40, 880), "grid[6, 9] is row 157 of vectors: 157 - 4 = 153 = 6 × 24 + 9", font=f, fill=INK)
    d.text((40, 935), "each square of the grid is one vector of 128 numbers", font=f, fill=INK)
    img.save(out)


def real_score(out: Path, page: Path) -> None:
    """The question's 24 vectors against page 200's 755: the [24, 755] table, its row maxima and their sum."""
    from PIL import Image as PILImage

    from mmsearch.model import Embedder

    e = Embedder()
    pv = e.embed_pages([PILImage.open(page)])[0]
    q, tokens = e.embed_query("Which relay handles a manual start of the descent engine?")
    sims = q @ pv.vectors.T
    img, d = canvas(1070)
    f, fs = font(34), font(30)
    d.text((40, 20), "qv @ p.T: [24, 128] × [128, 755] -> [24, 755]", font=f, fill=INK)
    # the table as a heat map, 755 columns drawn 700 pixels wide, 36 pixels a row
    x0, y0, rh, hw = 40, 130, 36, 700
    lo, hi = sims.min(), sims.max()
    t = (sims - lo) / (hi - lo)
    heat = np.stack([255 - 200 * t, 255 - 120 * t, np.full_like(t, 255)], axis=-1)
    heat = np.clip(heat, 0, 255).astype(np.uint8)
    hm = PILImage.fromarray(heat).resize((hw, 24 * rh), PILImage.NEAREST)
    img.paste(hm, (x0, y0))
    d.rectangle([x0, y0, x0 + hw, y0 + 24 * rh], outline=INK, width=2)
    best = sims.argmax(axis=1)
    for r, c in enumerate(best):
        cx = x0 + c * hw / 755
        d.ellipse([cx - 9, y0 + r * rh + 9, cx + 9, y0 + r * rh + 27], fill=RED)
    d.text((x0, y0 - 50), "755 page vectors across; 24 query vectors down", font=fs, fill=INK)
    text_c(d, x0 + hw / 2, y0 + 24 * rh + 35, "red dot: each row's highest value; darker: higher", fs)
    # the maxima column
    mx = x0 + hw + 70
    arrow(d, x0 + hw + 8, y0 + 12 * rh, mx - 8, y0 + 12 * rh)
    d.text((mx, y0 - 50), ".max(dim=1)", font=mono(28), fill=INK)
    vals = sims.max(axis=1)
    for r, v in enumerate(vals):
        d.rectangle([mx, y0 + r * rh, mx + 150, y0 + r * rh + rh], fill=ORDINARY, outline=INK, width=1)
        text_c(d, mx + 75, y0 + r * rh + rh / 2, f"{v:.4f}", mono(28))
    d.text((mx + 40, y0 + 24 * rh + 15), "[24]", font=mono(30), fill=INK)
    mid = y0 + 12 * rh
    arrow(d, mx + 165, mid, mx + 320, mid)
    d.text((mx + 175, mid - 55), ".sum()", font=mono(28), fill=INK)
    d.text((mx + 170, mid + 20), f"{vals.sum():.4f}", font=font(40), fill=INK)
    d.text((mx + 200, mid + 75), "[ ]", font=mono(30), fill=INK)
    img.save(out)


def dtypes(out: Path) -> None:
    """float32 and bfloat16, bit by bit: sign, exponent, significand."""
    img, d = canvas(560)
    f, fs = font(36), font(30)
    s = 36
    for k, (name, man, nbytes) in enumerate([("float32", 23, 4), ("bfloat16", 7, 2)]):
        y = 40 + k * 230
        d.text((40, y), f"{name}: {1 + 8 + man} bits, {nbytes} bytes", font=f, fill=INK)
        x = 40
        for i in range(1 + 8 + man):
            col = SPECIAL if i == 0 else TEXT_TOK if i < 9 else CELL
            d.rectangle([x + i * s, y + 60, x + i * s + s, y + 60 + s * 1.6], fill=col, outline=INK, width=2)
        text_c(d, x + s / 2, y + 60 + s * 1.6 + 28, "sign", fs)
        text_c(d, x + 5 * s, y + 60 + s * 1.6 + 28, "exponent: 8", fs)
        text_c(d, x + (9 + man / 2) * s, y + 60 + s * 1.6 + 28, f"significand: {man}", fs)
    d.text((40, 490), "the same 8 exponent bits: the same range; fewer significand bits: less precision",
           font=font(30), fill=INK)
    img.save(out)


def devices(out: Path) -> None:
    """Two devices: a tensor is moved with .to(); an operation needs its tensors on one device."""
    img, d = canvas(640)
    f, fs = font(36), font(30)
    mf = mono(30)
    boxes = [(40, "cpu", "the CPU"), (760, "mps", "the Mac's GPU")]
    for x, name, label in boxes:
        d.rounded_rectangle([x, 40, x + 500, 330], radius=18, outline=INK, width=3)
        d.text((x + 20, 55), f'device "{name}": {label}', font=fs, fill=INK)
    grid(d, 120, 160, [[1, 0, 2, 0]], 64, SPECIAL, font(32))
    grid(d, 840, 160, [[1, 0, 2, 0]], 64, SPECIAL, font(32))
    arrow(d, 560, 170, 740, 170)
    d.text((575, 115), '.to("mps")', font=mono(26), fill=INK)
    arrow(d, 740, 240, 560, 240)
    d.text((585, 255), ".cpu()", font=mono(26), fill=INK)
    d.text((40, 400), "a tensor on mps + a tensor on cpu:", font=f, fill=INK)
    d.text((40, 460), "RuntimeError: Expected all tensors to be on the same device", font=mono(26), fill=RED)
    d.text((40, 530), "move one first, then compute; the result stays on that device", font=fs, fill=INK)
    img.save(out)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    ranks(out / "ch00t-ranks.png")
    axes(out / "ch00t-axes.png")
    indexing(out / "ch00t-indexing.png")
    reshape(out / "ch00t-reshape.png")
    elementwise(out / "ch00t-elementwise.png")
    broadcasting(out / "ch00t-broadcasting.png")
    matmul(out / "ch00t-matmul.png")
    max_sum(out / "ch00t-max-sum.png")
    batched(out / "ch00t-batched.png")
    real_batch(out / "ch00t-real-batch.png")
    pixel_row(out / "ch00t-pixel-row.png")
    real_output(out / "ch00t-real-output.png")
    dtypes(out / "ch00t-dtypes.png")
    devices(out / "ch00t-devices.png")
    real_score(out / "ch00t-real-score.png", Path("corpus/apollo-lm/pages/n200.jpg"))
