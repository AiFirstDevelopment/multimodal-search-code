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


A0, A1, A2 = (200, 60, 60), (40, 130, 60), (60, 80, 200)


def label_arrow(d, x0, y0, x1, y1, text, tx, ty, color, f):
    double_arrow(d, x0, y0, x1, y1, color)
    d.text((tx, ty), text, font=f, fill=color)


def dims(out: Path) -> None:
    """A scalar, a vector and a matrix: 0, 1 and 2 axes, each axis arrowed and numbered."""
    img, d = canvas(470)
    f, fs, fn = font(38), font(30), font(34)
    c = 60
    d.text((40, 20), "a single number", font=f, fill=INK)
    grid(d, 90, 150, [[7]], c, ORDINARY, fn)
    d.text((40, 390), "0 axes", font=f, fill=INK)

    d.text((350, 20), "vector", font=f, fill=INK)
    grid(d, 350, 150, [QUERY[0]], c, SPECIAL, fn)
    label_arrow(d, 360, 240, 350 + 4 * c - 10, 240, "axis 0", 400, 260, A0, fs)
    d.text((350, 390), "1 axis", font=f, fill=INK)

    d.text((800, 20), "matrix", font=f, fill=INK)
    mx, my = 860, 100
    grid(d, mx, my, PAGES[0], c, CELL, fn)
    label_arrow(d, mx - 30, my + 10, mx - 30, my + 3 * c - 10, "axis 0", mx - 140, my + 3 * c + 10, A0, fs)
    label_arrow(d, mx + 10, my + 3 * c + 30, mx + 4 * c - 10, my + 3 * c + 30, "axis 1", mx + 70,
                my + 3 * c + 45, A1, fs)
    d.text((800, 390), "2 axes", font=f, fill=INK)
    img.save(out)


def shape_fig(out: Path) -> None:
    """The shape: the size along each axis, for the vector and the matrix."""
    img, d = canvas(470)
    f, fs, fn = font(36), font(30), font(34)
    c = 60
    vx, vy = 60, 110
    grid(d, vx, vy, [QUERY[0]], c, SPECIAL, fn)
    label_arrow(d, vx + 10, vy + c + 30, vx + 4 * c - 10, vy + c + 30, "axis 0: 4", vx + 50, vy + c + 45, A0, fs)
    d.text((vx, 380), "shape [4]", font=mono(36), fill=INK)

    mx, my = 760, 60
    grid(d, mx, my, PAGES[0], c, CELL, fn)
    label_arrow(d, mx - 30, my + 10, mx - 30, my + 3 * c - 10, "axis 0: 3", mx - 190, my + 3 * c + 10, A0, fs)
    label_arrow(d, mx + 10, my + 3 * c + 30, mx + 4 * c - 10, my + 3 * c + 30, "axis 1: 4", mx + 50,
                my + 3 * c + 45, A1, fs)
    x = mx
    mf = mono(36)
    for part, color in (("shape [", INK), ("3", A0), (", ", INK), ("4", A1), ("]", INK)):
        d.text((x, 380), part, font=mf, fill=color)
        x += d.textlength(part, font=mf)
    img.save(out)


def scalar_shape(out: Path) -> None:
    """A scalar: no axes, so its shape lists no sizes."""
    img, d = canvas(220)
    fn = font(34)
    grid(d, 60, 70, [[7]], 70, ORDINARY, fn)
    d.text((190, 70), "scalar: no axes, no sizes to list", font=font(34), fill=INK)
    d.text((190, 125), "shape [ ]", font=mono(36), fill=INK)
    img.save(out)


def stack_fig(out: Path) -> None:
    """Two [3, 4] matrices stacked into one [2, 3, 4] tensor, with axis 0 labelled."""
    img, d = canvas(490)
    f, fs, fn = font(36), font(30), font(32)
    c = 52
    for p in range(2):
        x = 40 + p * (4 * c + 50)
        grid(d, x, 120, PAGES[p], c, PAGE_COLOR[p], fn)
        text_c(d, x + 2 * c, 90, "[3, 4]", mono(30))
    arrow(d, 40 + 2 * (4 * c + 50) - 20, 120 + 1.5 * c, 40 + 2 * (4 * c + 50) + 80, 120 + 1.5 * c)
    d.text((40 + 2 * (4 * c + 50) - 30, 120 + 1.5 * c + 15), "stacked", font=fs, fill=INK)
    # the block: matrix 1 behind matrix 0, offset up and right
    bx, by, off = 900, 190, 50
    grid(d, bx + off, by - off, PAGES[1], c, TEXT_TOK, fn)
    grid(d, bx, by, PAGES[0], c, CELL, fn)
    label_arrow(d, bx - 15, by - 10, bx + off - 15, by - off - 10, "axis 0: 2", bx - 150, by - off - 40, A0, fs)
    d.text((bx - 10, by + 3 * c + 30), "shape [2, 3, 4]", font=mono(34), fill=INK)
    d.text((40, 420), "axis 0 picks a matrix (2), axis 1 a row (3), axis 2 a number (4)", font=fs, fill=INK)
    img.save(out)


def numel(out: Path) -> None:
    """The number of elements: 2 matrices × 3 rows × 4 numbers = 24."""
    img, d = canvas(420)
    fs, fn = font(32), font(28)
    c = 48
    k = 0
    for p in range(2):
        x = 40 + p * (4 * c + 60)
        for r in range(3):
            for q in range(4):
                k += 1
                x0, y0 = x + q * c, 80 + r * c
                d.rectangle([x0, y0, x0 + c, y0 + c], fill=PAGE_LIGHT[p], outline=INK, width=2)
                text_c(d, x0 + c / 2, y0 + c / 2, str(k), fn)
        text_c(d, x + 2 * c, 50, f"matrix {p}", fs)
    d.text((40, 260), "each square numbered once: 24 squares", font=fs, fill=INK)
    d.text((40, 320), "2 × 3 × 4 = 24 elements", font=font(36), fill=INK)
    img.save(out)


def batch_axis(out: Path) -> None:
    """The batch axis: one entry per input. pages has one of size 2; one page alone, size 1; the query has none."""
    img, d = canvas(490)
    f, fs, fn = font(34), font(30), font(28)
    c = 42
    d.text((40, 20), "pages: [2, 3, 4]", font=mono(32), fill=INK)
    for p in range(2):
        x = 40 + p * (4 * c + 30)
        grid(d, x, 120, PAGES[p], c, PAGE_COLOR[p], fn)
        text_c(d, x + 2 * c, 95, f"input {p}", fs)
    label_arrow(d, 40 + 2 * c, 290, 40 + 4 * c + 30 + 2 * c, 290, "batch axis: 2", 60, 310, A0, fs)

    x = 520
    d.text((x, 20), "one page: [1, 3, 4]", font=mono(32), fill=INK)
    grid(d, x, 120, PAGES[0], c, CELL, fn)
    text_c(d, x + 2 * c, 95, "input 0", fs)
    d.text((x, 310), "batch axis: 1", font=fs, fill=A0)

    x = 940
    d.text((x, 20), "query: [2, 4]", font=mono(32), fill=INK)
    grid(d, x, 120, QUERY, c, SPECIAL, fn)
    d.text((x, 310), "no batch axis", font=fs, fill=INK)
    d.text((40, 430), "the batch axis is axis 0, with one entry per input", font=f, fill=INK)
    img.save(out)


def index_cases(out: Path, cases, h=460) -> None:
    """Index expressions on pages: the elements each one picks, in yellow, and the result's shape."""
    img, d = canvas(h)
    fs, fn = font(32), font(32)
    c = 52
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


def reshape_rule(out: Path) -> None:
    """Which shapes 12 elements can take, and -1 computed from the other sizes."""
    img, d = canvas(420)
    mf = mono(34)
    rows = [("x.reshape(3, 4)", "3 × 4 = 12", "allowed", A1),
            ("x.reshape(2, 6)", "2 × 6 = 12", "allowed", A1),
            ("x.reshape(5, 2)", "5 × 2 = 10", "error: 12 elements needed", RED),
            ("x.reshape(2, -1)", "-1 = 12 ÷ 2 = 6", "shape [2, 6]", A1)]
    d.text((40, 20), "x = torch.arange(12): 12 elements", font=font(36), fill=INK)
    for k, (expr, calc, verdict, col) in enumerate(rows):
        y = 100 + k * 75
        d.text((40, y), expr, font=mf, fill=INK)
        d.text((440, y), calc, font=mf, fill=INK)
        d.text((830, y), verdict, font=font(32), fill=col)
    img.save(out)


def view_copy(out: Path) -> None:
    """A view shares the original's numbers in memory; a copy has its own."""
    img, d = canvas(560)
    f, fs, fn = font(34), font(30), font(28)
    c = 50
    d.text((40, 20), "a view: one block of memory, two tensors", font=f, fill=INK)
    grid(d, 40, 140, [list(range(12))], c, LIGHT_BLUE, fn)
    d.text((40, 80), "memory", font=fs, fill=INK)
    d.text((700, 75), "x: [12]", font=mono(30), fill=INK)
    d.text((700, 205), "x.reshape(3, 4): [3, 4]", font=mono(30), fill=INK)
    arrow(d, 690, 95, 40 + 12 * c - 20, 140)
    arrow(d, 690, 225, 40 + 12 * c - 20, 190)
    d.text((40, 300), "a copy: its own block of memory", font=f, fill=INK)
    grid(d, 40, 380, [list(range(12))], c, LIGHT_BLUE, fn)
    grid(d, 40, 470, [list(range(12))], c, LIGHT_ORANGE, fn)
    d.text((700, 385), "original", font=fs, fill=INK)
    d.text((700, 475), "copy", font=fs, fill=INK)
    img.save(out)


def scalar_mul(out: Path) -> None:
    """pages[0] * 2: the number applied to every element."""
    img, d = canvas(320)
    f, fn = font(36), font(34)
    c = 60
    a = np.array(PAGES[0])
    y = 80
    d.text((40, 15), "pages[0] * 2", font=mono(34), fill=INK)
    hi = lambda base: (lambda r, k: ORDINARY if (r, k) == (1, 3) else base)
    x1, _ = grid(d, 40, y, a.tolist(), c, hi(CELL), fn)
    text_c(d, x1 + 45, y + 1.5 * c, "×", font(56))
    grid(d, x1 + 90, y + c, [[2]], c, PAD, fn)
    text_c(d, x1 + 90 + c + 45, y + 1.5 * c, "=", font(56))
    x3, _ = grid(d, x1 + 90 + c + 90, y, (a * 2).tolist(), c, hi(PAD), fn)
    d.text((x3 + 30, y + 40), "2 × 2 = 4", font=f, fill=INK)
    d.text((x3 + 30, y + 90), "at [1, 3]", font=f, fill=INK)
    img.save(out)


def broadcast_rule(out: Path) -> None:
    """The broadcasting rule: sizes compared from the last axis."""
    img, d = canvas(600)
    f, fs = font(34), font(30)
    mf = mono(34)
    d.text((40, 20), "sizes lined up from the last axis", font=f, fill=INK)
    cols = [700, 800, 900]
    cases = [(["", "3", "4"], ["", "3", "1"], ["", "3", "4"], "4 and 1: one is 1", A1),
             (["2", "3", "4"], ["", "3", "4"], ["2", "3", "4"], "one tensor has no axis", A1),
             (["", "3", "4"], ["", "2", "4"], None, "3 and 2: error", RED)]
    for k, (a, b, r, note, col) in enumerate(cases):
        y = 100 + k * 165
        for j in range(3):
            text_c(d, cols[j], y + 20, a[j] or "-", mf)
            text_c(d, cols[j], y + 65, b[j] or "-", mf)
        d.line([(cols[0] - 40, y + 95), (cols[2] + 40, y + 95)], fill=INK, width=2)
        if r:
            for j in range(3):
                if r[j]:
                    text_c(d, cols[j], y + 115, r[j], mono(34), fill=col)
        d.text((40, y + 40), note, font=fs, fill=col)
        d.text((cols[2] + 80, y + 95), "result" if r else "", font=fs, fill=INK)
    img.save(out)


def norm_fig(out: Path) -> None:
    """m.norm(dim=1, keepdim=True): each row's length, kept as a [3, 1] column."""
    img, d = canvas(420)
    fs, fn = font(30), font(34)
    c = 66
    m = [[1, 1, 1, 1], [0, 0, 3, 4], [2, 0, 0, 0]]
    d.text((40, 20), "m.norm(dim=1, keepdim=True)", font=mono(34), fill=INK)
    x1, _ = grid(d, 40, 100, m, c, CELL, fn)
    for r, (calc, v) in enumerate([("√(1+1+1+1) = 2", 2), ("√(9+16) = 5", 5), ("√4 = 2", 2)]):
        y = 100 + r * c
        arrow(d, x1 + 20, y + c / 2, x1 + 90, y + c / 2)
        d.text((x1 + 105, y + 15), calc, font=fs, fill=INK)
        grid(d, x1 + 420, y, [[v]], c, ORDINARY, fn)
    d.text((40, 100 + 3 * c + 30), "m: [3, 4]", font=mono(30), fill=INK)
    d.text((x1 + 400, 100 + 3 * c + 30), "[3, 1]", font=mono(30), fill=INK)
    img.save(out)


def dot(out: Path) -> None:
    """The dot product of q0 and v2: the products position by position, summed."""
    img, d = canvas(380)
    f, fn = font(36), font(34)
    c = 64
    q0, v2 = QUERY[0], PAGES[0][2]
    d.text((40, 20), "query[0] @ pages[0, 2]", font=mono(34), fill=INK)
    grid(d, 140, 90, [q0], c, SPECIAL, fn)
    grid(d, 140, 90 + c, [v2], c, CELL, fn)
    d.text((40, 90 + 15), "q0", font=f, fill=INK)
    d.text((40, 90 + c + 15), "v2", font=f, fill=INK)
    for k in range(4):
        text_c(d, 140 + k * c + c / 2, 90 + 2 * c + 35, f"{q0[k] * v2[k]}", fn)
    d.text((40, 90 + 2 * c + 15), "×", font=font(40), fill=INK)
    d.text((40, 300), "1×2 + 0×0 + 2×2 + 0×0 = 6", font=f, fill=INK)
    img.save(out)


def matmul_shapes(out: Path) -> None:
    """[2, 4] @ [4, 3] -> [2, 3]: inner sizes match; entry [i, j] is row i times column j."""
    img, d = canvas(420)
    f, fs = font(34), font(30)
    s = 50
    boxes = [(80, 2, 4, SPECIAL, "[2, 4]"), (420, 4, 3, CELL, "[4, 3]"), (760, 2, 3, PAD, "[2, 3]")]
    for x, r, c, col, lab in boxes:
        d.rectangle([x, 90, x + c * s, 90 + r * s], fill=col, outline=INK, width=3)
        text_c(d, x + c * s / 2, 60, lab, mono(32))
    d.rectangle([80, 90, 80 + 4 * s, 90 + s], fill=ORDINARY, outline=INK, width=3)
    d.rectangle([420 + s, 90, 420 + 2 * s, 90 + 4 * s], fill=ORDINARY, outline=INK, width=3)
    d.rectangle([760 + s, 90, 760 + 2 * s, 90 + s], fill=ORDINARY, outline=INK, width=3)
    text_c(d, 80 + 4 * s + 55, 140, "@", font(48))
    text_c(d, 420 + 3 * s + 55, 140, "=", font(48))
    d.text((40, 310), "inner sizes: 4 and 4, equal; result: the outer sizes, [2, 3]", font=fs, fill=INK)
    d.text((40, 355), "entry [0, 1] = row 0 of the first · column 1 of the second", font=fs, fill=INK)
    img.save(out)


def transpose_fig(out: Path, batched=False) -> None:
    """.T on a matrix, or transpose(1, 2) on the [2, 3, 4] tensor: rows become columns."""
    img, d = canvas(480 if not batched else 420)
    fs, fn = font(30), font(28 if batched else 32)
    c = 44 if batched else 56
    pages = range(2) if batched else range(1)
    title = "pages.transpose(1, 2): [2, 3, 4] -> [2, 4, 3]" if batched else "pages[0].T: [3, 4] -> [4, 3]"
    d.text((40, 20), title, font=mono(32), fill=INK)
    for i, p in enumerate(pages):
        a = np.array(PAGES[p])
        y = 100
        x = 40 + i * 640
        grid(d, x, y, a.tolist(), c, lambda r, k, p=p: PAGE_COLOR[p] if r == 2 else PAGE_LIGHT[p], fn)
        for r in range(3):
            text_c(d, x + 4 * c + 30, y + r * c + c / 2, f"v{r}", fs)
        ax = x + 4 * c + 90
        arrow(d, ax, y + 1.5 * c, ax + 70, y + 1.5 * c)
        tx = ax + 90
        grid(d, tx, y, a.T.tolist(), c, lambda r, k, p=p: PAGE_COLOR[p] if k == 2 else PAGE_LIGHT[p], fn)
        for k in range(3):
            text_c(d, tx + k * c + c / 2, y + 4 * c + 25, f"v{k}", fs)
        if batched:
            text_c(d, x + 2 * c, y + 3 * c + 30, f"page {p}", fs)
    d.text((40, 100 + 4 * c + 70), "each page vector, a row before, is a column after", font=fs, fill=INK)
    img.save(out)


def max_only(out: Path) -> None:
    """max(dim=1): the highest value in each row, and its column."""
    img, d = canvas(380)
    fs, fn = font(30), font(36)
    c = 80
    sims = [[1, 2, 6], [1, 2, 0]]
    best = [int(np.argmax(r)) for r in sims]
    y = 90
    d.text((40, 20), "sims.max(dim=1)", font=mono(34), fill=INK)
    x1, _ = grid(d, 90, y, sims, c, lambda r, k: ORDINARY if k == best[r] else PAD, fn)
    for r in range(2):
        text_c(d, 50, y + r * c + c / 2, f"q{r}", fs)
    d.text((90, y + 2 * c + 15), "[2, 3]", font=mono(30), fill=INK)
    arrow(d, x1 + 30, y + c, x1 + 150, y + c)
    vx = x1 + 180
    grid(d, vx, y, [[6], [2]], c, ORDINARY, fn)
    d.text((vx - 10, y + 2 * c + 15), "values [2]", font=mono(28), fill=INK)
    ix = vx + c + 140
    grid(d, ix, y, [[2], [1]], c, PAD, fn)
    d.text((ix - 10, y + 2 * c + 15), "indices [2]", font=mono(28), fill=INK)
    img.save(out)


def sum_only(out: Path) -> None:
    """sum() with no axis: every element added, one number."""
    img, d = canvas(330)
    fn = font(36)
    c = 80
    y = 80
    d.text((40, 20), "best.values.sum()", font=mono(34), fill=INK)
    grid(d, 90, y, [[6], [2]], c, ORDINARY, fn)
    d.text((70, y + 2 * c + 15), "[2]", font=mono(30), fill=INK)
    arrow(d, 210, y + c, 380, y + c)
    d.text((215, y + c - 60), "6 + 2", font=font(34), fill=INK)
    grid(d, 400, y + c / 2, [[8]], c, G, fn)
    d.text((410, y + 2 * c + 15), "[ ]", font=mono(30), fill=INK)
    img.save(out)


def frames(out: Path) -> None:
    """An image as 2 identical frames; the model's patches are 2 frames deep, so 1 time step."""
    img, d = canvas(470)
    fs = font(30)
    s = 150
    d.rectangle([40, 120, 40 + s, 120 + s], fill=LIGHT_BLUE, outline=INK, width=3)
    text_c(d, 40 + s / 2, 120 + s + 35, "the image", fs)
    arrow(d, 220, 195, 330, 195)
    for k in (1, 0):
        x, y = 350 + k * 80, 130 - k * 60
        d.rectangle([x, y, x + s, y + s], fill=LIGHT_BLUE, outline=INK, width=3)
        text_c(d, x + s / 2 + (25 if k else 0), y + (25 if k else s / 2), f"frame {k}", font(28) if k else fs)
    text_c(d, 420, 120 + s + 35, "2 identical frames", fs)
    arrow(d, 600, 195, 710, 195)
    # one patch 2 frames deep
    x, y, p = 790, 150, 90
    for k in (1, 0):
        d.rectangle([x + k * 30, y - k * 30, x + k * 30 + p, y - k * 30 + p], fill=CELL, outline=INK, width=3)
    d.text((x + p + 50, y - 10), "one patch:", font=fs, fill=INK)
    d.text((x + p + 50, y + 30), "14 × 14 pixels,", font=fs, fill=INK)
    d.text((x + p + 50, y + 70), "2 frames deep", font=fs, fill=INK)
    d.text((40, 380), "2 frames ÷ 2 frames per patch = 1 time step", font=font(34), fill=INK)
    img.save(out)


def real_slice(out: Path) -> None:
    """The output [1, 755, 128]: [0] drops the batch axis, [4:748] keeps the cells' 744 vectors."""
    img, d = canvas(740)
    fs = font(30)
    mf = mono(30)
    w, h = 110, 480
    y0 = 100
    steps = [(60, "out: [1, 755, 128]", None), (480, "out[0]: [755, 128]", None), (900, "[4:748]: [744, 128]", 1)]
    for x, lab, only in steps:
        d.text((x - 20, 30), lab, font=mf, fill=INK)
        ends = [0, 14, h - 18, h]
        parts = list(zip(ends[:-1], ends[1:], [TEXT_TOK, CELL, TEXT_TOK]))
        for i, (a, b, col) in enumerate(parts):
            if only is not None and i != only:
                continue
            d.rectangle([x, y0 + a, x + w, y0 + b], fill=col, outline=INK, width=2)
        text_c(d, x + w / 2, y0 + h + 30, "128 across", fs)
    d.rectangle([50, 90, 50 + w + 20, y0 + h + 10], outline=A0, width=4)
    d.text((60, y0 + h + 60), "batch axis: 1 page", font=fs, fill=A0)
    arrow(d, 200, 340, 460, 340)
    d.text((290, 290), "[0]", font=mf, fill=INK)
    arrow(d, 620, 340, 880, 340)
    d.text((690, 290), "[4:748]", font=mf, fill=INK)
    d.text((610, 110), "rows 0-3", font=fs, fill=INK)
    d.text((610, y0 + h - 40), "rows 748-754", font=fs, fill=INK)
    img.save(out)


def real_grid(out: Path) -> None:
    """The cells' 744 vectors reshaped to the page's grid; grid[6, 9] is vector 157."""
    img, d = canvas(900)
    f, fs = font(34), font(30)
    d.text((40, 20), "vectors[4:748].reshape(31, 24, 128)", font=mono(32), fill=INK)
    gx, gy, s = 60, 100, 22
    for r in range(31):
        for c in range(24):
            col = RED if (r, c) == (6, 9) else (CELL if (r + c) % 2 == 0 else LIGHT_BLUE)
            d.rectangle([gx + c * s, gy + r * s, gx + c * s + s, gy + r * s + s], fill=col, outline=(250, 250, 250))
    d.rectangle([gx, gy, gx + 24 * s, gy + 31 * s], outline=INK, width=3)
    text_c(d, gx + 12 * s, gy + 31 * s + 30, "24 columns", fs)
    d.text((gx + 24 * s + 12, gy + 15 * s - 20), "31 rows", font=fs, fill=INK)
    d.text((gx + 9 * s - 60, gy + 6 * s - 45), "grid[6, 9]", font=mono(26), fill=RED)
    tx = 720
    for k, line in enumerate(["each square: one vector", "of 128 numbers", "",
                              "grid[6, 9] is vector 157:", "157 - 4 = 153", "153 = 6 × 24 + 9", "",
                              "its cell holds the label K7"]):
        d.text((tx, 140 + k * 48), line, font=f, fill=RED if k in (3, 7) else INK)
    img.save(out)


def query_tokens(out: Path, tokens) -> None:
    """The question's 24 tokens: 2 before, 11 of the question, 10 query augmentation tokens, a line break."""
    img, d = canvas(700)
    fs = font(30)
    mf = mono(26)
    groups = [(tokens[:2], SPECIAL, "added before: 2"), (tokens[2:13], CELL, "the question: 11"),
              (tokens[13:23], TEXT_TOK, "query augmentation tokens: 10"), (tokens[23:], SPECIAL, "line break: 1")]
    x, y = 40, 40
    for toks, col, lab in groups:
        d.text((40, y), lab, font=fs, fill=INK)
        y += 50
        x = 40
        for t in toks:
            t = t.replace("Ġ", " ").replace("Ċ", "\\n")
            w = d.textlength(t, font=mf) + 20
            if x + w > W - 40:
                x, y = 40, y + 60
            d.rectangle([x, y, x + w, y + 46], fill=col, outline=INK, width=2)
            d.text((x + 10, y + 8), t, font=mf, fill=INK)
            x += w + 8
        y += 80
    d.text((40, y), f"{len(tokens)} tokens, so {len(tokens)} vectors", font=font(34), fill=INK)
    img.save(out)


def renorm(out: Path, lengths) -> None:
    """The first 4 lengths in bfloat16, and after .float() and dividing by them again."""
    img, d = canvas(400)
    fs, fn = font(30), font(30)
    c = 66
    d.text((40, 20), "p = vectors.float(): the first 4 of 755 lengths", font=font(32), fill=INK)
    grid(d, 40, 80, [[f"{v:.4f}" for v in lengths]], c, PAD, fn, cw=150)
    arrow(d, 340, 80 + c + 10, 340, 80 + c + 90)
    d.text((370, 80 + c + 25), "p / p.norm(dim=1, keepdim=True)", font=mono(28), fill=INK)
    grid(d, 40, 80 + c + 100, [["1.0000"] * 4], c, G, fn, cw=150)
    d.text((40, 340), "scaled in bfloat16, slightly off; scaled again in float32, length 1", font=fs, fill=INK)
    img.save(out)


def memory(out: Path) -> None:
    """ColQwen2's 2,209,182,336 parameters: 4.4 GB in bfloat16, 8.8 GB in float32."""
    img, d = canvas(330)
    f, fs = font(34), font(30)
    n = 2_209_182_336
    unit = 1000 / 8.9
    for k, (name, b, col) in enumerate([("bfloat16", 2, CELL), ("float32", 4, TEXT_TOK)]):
        y = 60 + k * 110
        gb = n * b / 1e9
        d.text((40, y + 10), f"{name}, {b} bytes", font=fs, fill=INK)
        d.rectangle([330, y, 330 + gb * unit * 0.75, y + 60], fill=col, outline=INK, width=2)
        d.text((340 + gb * unit * 0.75, y + 12), f"{gb:.1f} GB", font=f, fill=INK)
    d.text((40, 270), "2,209,182,336 parameters × bytes per number", font=fs, fill=INK)
    img.save(out)


def to_device(out: Path) -> None:
    """A tensor moved between devices: .to("mps") and .cpu()."""
    img, d = canvas(370)
    fs = font(30)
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
    img.save(out)


def same_device(out: Path) -> None:
    """One operation needs its tensors on one device."""
    img, d = canvas(330)
    f, fs = font(34), font(30)
    d.text((40, 30), "a tensor on mps + a tensor on cpu:", font=f, fill=INK)
    d.text((40, 90), "RuntimeError: Expected all tensors to be on the same device", font=mono(26), fill=RED)
    d.text((40, 170), "move one first, then compute:", font=f, fill=INK)
    d.text((40, 230), "out[0].cpu() + torch.ones(128)   -> on cpu", font=mono(28), fill=A1)
    img.save(out)


def crossed(d, x, y, parts, f):
    """Write a shape such as [2, 3, 4], with the parts marked True struck through in red. Returns the end x."""
    for text, strike in parts:
        w = d.textlength(text, font=f)
        d.text((x, y), text, font=f, fill=RED if strike else INK)
        if strike:
            d.line([(x - 4, y + f.size * 0.75), (x + w + 4, y + f.size * 0.15)], fill=RED, width=4)
        x += w
    return x


def axis_ops(out: Path) -> None:
    """Indexing answers an axis's question; a reduction answers it over all entries. Both remove the axis."""
    img, d = canvas(560)
    f, fs = font(34), font(30)
    mf = mono(36)
    rows = [("pages[1]", [("[", 0), ("2", 1), (", 3, 4]", 0)], "[3, 4]",
             "which page? answered: page 1"),
            ("pages[1, 2]", [("[", 0), ("2", 1), (", ", 0), ("3", 1), (", 4]", 0)], "[4]",
             "which page? page 1. which vector? vector 2"),
            ("pages.max(dim=1)", [("[2, ", 0), ("3", 1), (", 4]", 0)], "[2, 4]",
             "which vector? the highest, over all 3"),
            ("pages.sum(dim=0)", [("[", 0), ("2", 1), (", 3, 4]", 0)], "[3, 4]",
             "which page? added over both")]
    d.text((40, 20), "indexing", font=f, fill=INK)
    d.text((40, 290), "reducing along an axis", font=f, fill=INK)
    for k, (expr, parts, after, why) in enumerate(rows):
        y = 75 + k * 115 + (55 if k >= 2 else 0)
        d.text((40, y), expr, font=mono(30), fill=INK)
        x = crossed(d, 420, y - 4, parts, mf)
        arrow(d, x + 20, y + 18, x + 90, y + 18)
        d.text((x + 105, y - 4), after, font=mf, fill=INK)
        d.text((420, y + 45), why, font=fs, fill=A0)
    img.save(out)


def meaning_output(out: Path) -> None:
    """One page's vectors as a [755, 128] grid, and 4 pages as a [4, 755, 128] stack, every axis named."""
    img, d = canvas(720)
    f, fs = font(34), font(30)
    # one page
    x0, y0, w, h = 60, 110, 260, 460
    d.text((40, 20), "one page: [755, 128]", font=mono(32), fill=INK)
    ends = [0, 14, h - 18, h]
    for (a, b), col in zip([(ends[0], ends[1]), (ends[1], ends[2]), (ends[2], ends[3])], [TEXT_TOK, CELL, TEXT_TOK]):
        d.rectangle([x0, y0 + a, x0 + w, y0 + b], fill=col, outline=INK, width=2)
    for k in range(1, 8):
        d.line([(x0 + k * w / 8, y0), (x0 + k * w / 8, y0 + h)], fill=(250, 250, 250), width=1)
    double_arrow(d, x0 - 25, y0, x0 - 25, y0 + h, A0)
    d.text((x0 + w + 20, y0 + h / 2 - 60), "axis 0, 755:", font=fs, fill=A0)
    d.text((x0 + w + 20, y0 + h / 2 - 20), "which position", font=fs, fill=A0)
    d.text((x0 + w + 20, y0 + h / 2 + 20), "(a token or a cell)", font=fs, fill=A0)
    double_arrow(d, x0, y0 + h + 25, x0 + w, y0 + h + 25, A1)
    d.text((x0 - 20, y0 + h + 45), "axis 1, 128: which number", font=fs, fill=A1)
    d.text((x0 - 20, y0 + h + 85), "of the position's vector", font=fs, fill=A1)
    # four pages
    bx, by, bw, bh, off = 840, 200, 220, 380, 36
    d.text((700, 20), "4 pages: [4, 755, 128]", font=mono(32), fill=INK)
    for k in (3, 2, 1, 0):
        x, y = bx + k * off, by - k * off
        d.rectangle([x, y, x + bw, y + bh], fill=CELL if k == 0 else LIGHT_BLUE, outline=INK, width=2)
        text_c(d, x + bw / 2, y + bh - 25, f"page {k}" if k == 0 else "", fs)
    double_arrow(d, bx - 15, by + 15, bx + 3 * off - 15, by - 3 * off + 15, A2)
    d.text((620, by - 20), "axis 0, 4:", font=fs, fill=A2)
    d.text((620, by + 20), "which page", font=fs, fill=A2)
    d.text((700, by + bh + 20), "axis 1, 755: which position", font=fs, fill=A0)
    d.text((700, by + bh + 60), "axis 2, 128: which number", font=fs, fill=A1)
    img.save(out)


def meaning_input(out: Path) -> None:
    """The page as the model takes it: token ids [755] and patches' pixels [2976, 1176], every axis named."""
    img, d = canvas(620)
    fs = font(30)
    mf = mono(30)
    d.text((40, 20), "input_ids[0]: [755]", font=mf, fill=INK)
    vals = ["151644", "872", "198", "151652", "151655", "151655", "...", "151643"]
    x = 40
    for v in vals:
        w = d.textlength(v, font=mono(26)) + 20
        d.rectangle([x, 80, x + w, 130], fill=CELL if v == "151655" else TEXT_TOK if v != "..." else PAD,
                    outline=INK, width=2)
        d.text((x + 10, 90), v, font=mono(26), fill=INK)
        x += w + 6
    double_arrow(d, 40, 155, x - 6, 155, A0)
    d.text((40, 170), "axis 0, 755: which position; each number is a token id", font=fs, fill=A0)

    d.text((40, 260), "pixel_values: [2976, 1176]", font=mf, fill=INK)
    px, py, pw, ph = 60, 320, 420, 200
    for k in range(0, ph, 10):
        d.rectangle([px, py + k, px + pw, py + min(k + 10, ph)], fill=LIGHT_BLUE if (k // 10) % 2 else CELL)
    d.rectangle([px, py, px + pw, py + ph], outline=INK, width=3)
    double_arrow(d, px - 25, py, px - 25, py + ph, A0)
    double_arrow(d, px, py + ph + 25, px + pw, py + ph + 25, A1)
    d.text((px + pw + 30, py + 30), "axis 0, 2,976: which patch of the page", font=fs, fill=A0)
    d.text((px + pw + 30, py + 80), "axis 1, 1,176: which pixel value of the patch", font=fs, fill=A1)
    img.save(out)


def timing() -> dict:
    """The measured timings, from runs/ch00t-timing.txt."""
    t = {}
    for line in Path("runs/ch00t-timing.txt").read_text().splitlines():
        for key, name in (("python loop", "loop"), ("multiplication, cpu", "cpu"), ("multiplication, mps", "mps"),
                          ("4 calls", "calls"), ("1 call", "batch")):
            if key in line:
                t[name] = float(line.split()[-2])
    return t


def loop_vs_matmul(out: Path) -> None:
    """24 × 755 dot products as a Python loop, and as one multiplication: the measured times on this Mac."""
    t = timing()
    img, d = canvas(560)
    f, fs = font(34), font(30)
    d.text((40, 20), "the [24, 755] table of page 200, two ways", font=f, fill=INK)
    d.text((40, 90), "for i in range(24):", font=mono(28), fill=INK)
    d.text((40, 130), "    for j in range(755):", font=mono(28), fill=INK)
    d.text((40, 170), "        float(q[i] @ p[j])", font=mono(28), fill=INK)
    d.text((40, 215), "18,120 dot products, one at a time", font=fs, fill=INK)
    d.text((720, 130), "q @ p.T", font=mono(36), fill=INK)
    d.text((720, 215), "one operation", font=fs, fill=INK)
    rows = [("Python loop, cpu", t["loop"], TEXT_TOK), ("one multiplication, cpu", t["cpu"], CELL),
            ("one multiplication, mps", t["mps"], CELL)]
    scale = 700 / t["loop"]
    for k, (name, ms, col) in enumerate(rows):
        y = 300 + k * 70
        d.text((40, y + 8), name, font=fs, fill=INK)
        d.rectangle([420, y, 420 + max(ms * scale, 3), y + 50], fill=col, outline=INK, width=2)
        d.text((440 + max(ms * scale, 3), y + 8), f"{ms:g} ms", font=fs, fill=INK)
    d.text((40, 515), "measured on this Mac: tensor_timing.py, the fastest of several runs", font=font(28), fill=INK)
    img.save(out)


def batching(out: Path) -> None:
    """4 pages of one size: 4 model calls of [1, ...] or 1 call of [4, ...], measured on this Mac."""
    t = timing()
    img, d = canvas(520)
    f, fs = font(34), font(30)
    d.text((40, 20), "4 pages: 4 calls of 1, or 1 call of 4", font=f, fill=INK)
    for k in range(4):
        d.rectangle([40 + k * 130, 90, 40 + k * 130 + 110, 150], fill=LIGHT_BLUE, outline=INK, width=2)
        text_c(d, 40 + k * 130 + 55, 120, "[1, 755]", mono(24))
    d.text((40, 165), "model(...) 4 times", font=mono(28), fill=INK)
    for k in (3, 2, 1, 0):
        d.rectangle([720 + k * 22, 110 - k * 22, 720 + k * 22 + 200, 110 - k * 22 + 60], fill=LIGHT_BLUE,
                    outline=INK, width=2)
    text_c(d, 820, 140, "[4, 755]", mono(26))
    d.text((720, 185), "model(...) once", font=mono(28), fill=INK)
    scale = 650 / t["calls"]
    for k, (name, s, col) in enumerate([("4 calls", t["calls"], TEXT_TOK), ("1 call of 4", t["batch"], CELL)]):
        y = 270 + k * 75
        d.text((40, y + 8), name, font=fs, fill=INK)
        d.rectangle([300, y, 300 + s * scale, y + 50], fill=col, outline=INK, width=2)
        d.text((320 + s * scale, y + 8), f"{s:.2f} s", font=fs, fill=INK)
    d.text((40, 450), "measured on this Mac's GPU: tensor_timing.py", font=font(28), fill=INK)
    img.save(out)


def storage(out: Path) -> None:
    """The [2, 3, 4] tensor's 24 numbers in one contiguous row of memory, and the steps (strides) between them."""
    img, d = canvas(520)
    fs, fn = font(30), font(26)
    c = 50
    d.text((40, 20), "pages in memory: 24 numbers of one dtype, one after another", font=font(32), fill=INK)
    flat = [v for page in PAGES for row in page for v in row]
    for k, v in enumerate(flat):
        x, y = 40 + (k % 24) * c, 110
        d.rectangle([x, y, x + c, y + c], fill=PAGE_COLOR[k // 12] if (k // 4) % 2 == 0 else PAGE_LIGHT[k // 12],
                    outline=INK, width=2)
        text_c(d, x + c / 2, y + c / 2, str(v), fn)
    text_c(d, 40 + 6 * c, 190, "page 0", fs)
    text_c(d, 40 + 18 * c, 190, "page 1", fs)
    d.text((40, 250), "pages.stride() = (12, 4, 1): the steps through memory", font=mono(28), fill=INK)
    for k, (step, what, col) in enumerate([(12, "next page", A0), (4, "next vector", A1), (1, "next number", A2)]):
        d.text((40, 310 + k * 50), f"axis {k}: {step} number{'s' if step > 1 else ''} ahead = the {what}", font=fs, fill=col)
    img.save(out)


def unit_circle(out: Path) -> None:
    """Unit vectors in 2-D: the projection of a page vector onto the query is the dot product, cos θ."""
    img, d = canvas(560)
    fs = font(30)
    R = 150
    cases = [(25, "near"), (90, "perpendicular"), (160, "opposite")]
    qa = np.radians(15)
    for i, (deg, name) in enumerate(cases):
        cx, cy = 210 + i * 430, 270
        d.ellipse([cx - R, cy - R, cx + R, cy + R], outline=(180, 180, 180), width=2)
        q = np.array([np.cos(qa), -np.sin(qa)])
        pa = qa + np.radians(deg)
        p = np.array([np.cos(pa), -np.sin(pa)])
        cos = float(np.cos(np.radians(deg)))
        # the query's line, extended both ways, thin
        d.line([(cx - R * q[0], cy - R * q[1]), (cx + R * q[0], cy + R * q[1])], fill=(210, 210, 210), width=2)
        foot = cos * q
        d.line([(cx + R * p[0], cy + R * p[1]), (cx + R * foot[0], cy + R * foot[1])], fill=INK, width=2)
        d.line([(cx, cy), (cx + R * foot[0], cy + R * foot[1])], fill=TEXT_TOK if cos >= 0 else RED, width=16)
        arrow(d, cx, cy, cx + R * q[0], cy + R * q[1], width=4)
        d.line([(cx, cy), (cx + R * p[0], cy + R * p[1])], fill=CELL, width=4)
        d.ellipse([cx + R * p[0] - 7, cy + R * p[1] - 7, cx + R * p[0] + 7, cy + R * p[1] + 7], fill=CELL)
        d.text((cx + R * q[0] + 8, cy + R * q[1] - 10), "q", font=fs, fill=INK)
        d.text((cx + R * p[0] + 8, cy + R * p[1] - 34), "v", font=fs, fill=CELL)
        text_c(d, cx, 40, f"{name}: θ = {deg}°", fs)
        text_c(d, cx, cy + R + 50, f"q · v = cos θ = {cos:.2f}", fs)
    d.text((40, 515), "orange: the projection of v onto q; its length is the dot product (red: negative)",
           font=font(28), fill=INK)
    img.save(out)


def normalize_2d(out: Path) -> None:
    """Dividing a vector by its length puts it on the unit circle: (3, 4) -> (0.6, 0.8), (2, 0) -> (1, 0)."""
    img, d = canvas(560)
    fs = font(30)
    s = 80
    for i, title in enumerate(["before: lengths 5 and 2", "after dividing by the length: 1"]):
        ox, oy = 120 + i * 640, 470
        d.line([(ox - 20, oy), (ox + 5 * s, oy)], fill=(180, 180, 180), width=2)
        d.line([(ox, oy + 20), (ox, oy - 5 * s)], fill=(180, 180, 180), width=2)
        if i == 1:
            d.arc([ox - s * 4, oy - s * 4, ox + s * 4, oy + s * 4], 270, 360, fill=(160, 160, 160), width=2)
        text_c(d, ox + 2.5 * s, 30, title, fs)
        k = 1 if i == 0 else 4  # draw the unit vectors 4 times larger to read them
        for (vx, vy), col in (((3, 4), CELL), ((2, 0), TEXT_TOK)):
            n = (vx * vx + vy * vy) ** 0.5
            ux, uy = (vx, vy) if i == 0 else (vx / n, vy / n)
            arrow(d, ox, oy, ox + ux * s * k, oy - uy * s * k, width=5)
            lab = f"({vx}, {vy})" if i == 0 else f"({ux:.1f}, {uy:.1f})"
            d.text((ox + ux * s * k + 10, oy - uy * s * k - 40), lab, font=fs, fill=INK)
    d.text((750, 500), "circle: length 1 (drawn 4 times larger)", font=font(26), fill=INK)
    img.save(out)


def matmul_cos(out: Path) -> None:
    """The tiny query and page 0 scaled to length 1: query @ page.T is every cosine at once; max and sum."""
    q = np.array(QUERY, float)
    p = np.array(PAGES[0], float)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    cs = q @ p.T
    best = cs.argmax(axis=1)
    img, d = canvas(570)
    fs, fn = font(30), font(30)
    c, cw = 80, 120
    gx, gy = 120, 120
    d.text((40, 20), "query @ pages[0].T, every vector of length 1: [2, 3] cosines", font=font(32), fill=INK)
    for k in range(3):
        text_c(d, gx + k * cw + cw / 2, gy - 25, f"v{k}", fs)
    for r in range(2):
        text_c(d, gx - 40, gy + r * c + c / 2, f"q{r}", fs)
    grid(d, gx, gy, [[f"{v:.3f}" for v in row] for row in cs], c,
         lambda r, k: ORDINARY if k == best[r] else PAD, fn, cw=cw)
    # the cell q0, v2 and its pair of arrows
    ang = float(np.degrees(np.arccos(cs[0, 2])))
    ax, ay, L = 700, 260, 220
    arrow(d, ax, ay, ax + L, ay, width=4)
    a = np.radians(ang)
    arrow(d, ax, ay, ax + L * np.cos(a), ay - L * np.sin(a), width=4)
    d.text((ax + L + 10, ay - 15), "q0", font=fs, fill=INK)
    d.text((ax + L * np.cos(a) + 10, ay - L * np.sin(a) - 30), "v2", font=fs, fill=INK)
    d.text((ax + L + 60, ay - 75), f"angle {ang:.0f}°", font=fs, fill=INK)
    d.line([(gx + 3 * cw, gy + c / 2), (ax - 10, ay - 30)], fill=RED, width=3)
    d.text((ax - 40, ay + 25), f"cos {ang:.0f}° = {cs[0, 2]:.3f}", font=fs, fill=INK)
    d.text((40, 340), f"max of each row: q0 points closest to v{best[0]}, q1 to v{best[1]}", font=fs, fill=INK)
    d.text((40, 390), f"sum of the maxima: {cs[0, best[0]]:.3f} + {cs[1, best[1]]:.3f} = "
                      f"{cs.max(axis=1).sum():.3f}, page 0's MaxSim", font=fs, fill=INK)
    d.text((40, 470), "q0 and v2 have 4 numbers each; they are drawn in the flat plane the two of them span,",
           font=font(28), fill=INK)
    d.text((40, 510), "where the angle between them is the same", font=font(28), fill=INK)
    img.save(out)


def axes(out: Path) -> None:
    """The [2, 3, 4] tensor with its three axes labelled."""
    img, d = canvas(740)
    f, fs, fn = font(38), font(32), font(36)
    c = 75
    xs = [190, 190 + 4 * c + 120]
    y = 150
    for p in range(2):
        text_c(d, xs[p] + 2 * c, y - 30, f"page {p}", f)
        grid(d, xs[p], y, PAGES[p], c, PAGE_COLOR[p], fn)
    # axis 0: across the pages
    double_arrow(d, xs[0] + 2 * c, 50, xs[1] + 2 * c, 50, A0)
    d.text((xs[1] + 4 * c + 40, 30), "axis 0, 2: which page?", font=fs, fill=A0)
    # axis 1: down the rows
    double_arrow(d, xs[0] - 40, y + 10, xs[0] - 40, y + 3 * c - 10, A1)
    d.text((20, y + 3 * c + 30), "axis 1, 3: which vector?", font=fs, fill=A1)
    # axis 2: along a row
    double_arrow(d, xs[1] + 10, y + 3 * c + 40, xs[1] + 4 * c - 10, y + 3 * c + 40, A2)
    d.text((xs[1] - 30, y + 3 * c + 70), "axis 2, 4: which number?", font=fs, fill=A2)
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
    """pages[0] + pages[1], position by position."""
    img, d = canvas(300)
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
    img, d = canvas(780)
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
    d.text((340, y + 62), "1 time step, 62 patches down, 48 across", font=fs, fill=INK)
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


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in [("dims", dims), ("shape", shape_fig), ("scalar-shape", scalar_shape), ("stack", stack_fig),
                     ("numel", numel), ("axes", axes), ("batch-axis", batch_axis), ("axis-ops", axis_ops),
                     ("meaning-input", meaning_input), ("meaning-output", meaning_output),
                     ("loop-vs-matmul", loop_vs_matmul), ("batching", batching), ("storage", storage),
                     ("reshape", reshape), ("reshape-rule", reshape_rule), ("view", view_copy),
                     ("elementwise", elementwise), ("scalar-mul", scalar_mul), ("broadcast-rule", broadcast_rule),
                     ("norm", norm_fig), ("broadcasting", broadcasting), ("normalize", normalize_2d),
                     ("dot", dot), ("unit-circle", unit_circle), ("matmul-shapes", matmul_shapes),
                     ("transpose", transpose_fig), ("matmul", matmul), ("matmul-cos", matmul_cos),
                     ("max", max_only), ("sum", sum_only),
                     ("transpose12", lambda o: transpose_fig(o, batched=True)), ("batched", batched),
                     ("frames", frames), ("real-batch", real_batch), ("pixel-row", pixel_row),
                     ("real-slice", real_slice), ("real-grid", real_grid),
                     ("renorm", lambda o: renorm(o, [0.9978, 0.9993, 1.0034, 1.0010])), ("dtypes", dtypes), ("memory", memory),
                     ("to-device", to_device), ("same-device", same_device)]:
        if len(sys.argv) > 2 and name not in sys.argv[2:]:
            continue
        fn(out / f"ch00t-{name}.png")
    for i, cases in enumerate([
            [("pages[1]", "[3, 4]", lambda p, r, k: p == 1),
             ("pages[1, 2]", "[4]", lambda p, r, k: p == 1 and r == 2),
             ("pages[1, 2, 3]", "[ ]   (the number 1)", lambda p, r, k: p == 1 and r == 2 and k == 3)],
            [("pages[:, 0]", "[2, 4]", lambda p, r, k: r == 0)],
            [("pages[0, 1:3]", "[2, 4]", lambda p, r, k: p == 0 and r in (1, 2))]]):
        name = ["index-int", "index-colon", "index-slice"][i]
        if len(sys.argv) > 2 and name not in sys.argv[2:]:
            continue
        index_cases(out / f"ch00t-{name}.png", cases, h=850 if len(cases) > 2 else 420)
    if len(sys.argv) <= 2 or "query-tokens" in sys.argv[2:] or "real-score" in sys.argv[2:]:
        from transformers import ColQwen2Processor
        proc = ColQwen2Processor.from_pretrained("vidore/colqwen2-v1.0-hf")
        ids = proc(text=["Which relay handles a manual start of the descent engine?"], return_tensors="pt")
        query_tokens(out / "ch00t-query-tokens.png", proc.tokenizer.convert_ids_to_tokens(ids["input_ids"][0]))
    if len(sys.argv) <= 2 or "real-score" in sys.argv[2:]:
        real_score(out / "ch00t-real-score.png", Path("corpus/apollo-lm/pages/n200.jpg"))
