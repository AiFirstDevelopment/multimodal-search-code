"""Appendix C: the arithmetic behind split.py, with no model in it, so the tests can check it."""
import numpy as np
from PIL import Image


def ink_box(gray: np.ndarray, window: tuple[int, int, int, int], dark: int = 128) -> tuple[int, int, int, int]:
    """The smallest box (left, top, right, bottom; right and bottom one past the last pixel) around the pixels
    darker than `dark` inside `window`, on a page given as a 2-D array of gray values."""
    left, top, right, bottom = window
    ys, xs = np.nonzero(gray[top:bottom, left:right] < dark)
    return (left + int(xs.min()), top + int(ys.min()), left + int(xs.max()) + 1, top + int(ys.max()) + 1)


def cells_under(box, rows: int, cols: int, width: int, height: int) -> list[int]:
    """The number of every cell that holds part of `box` (pixels, right and bottom one past the end)."""
    cw, ch = width / cols, height / rows
    r0, r1 = int(box[1] // ch), int((box[3] - 1) // ch)
    c0, c1 = int(box[0] // cw), int((box[2] - 1) // cw)
    return [r * cols + c for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]


def moved(image: Image.Image, dx: int, dy: int) -> Image.Image:
    """The image moved dx pixels right and dy pixels down on white paper of the same size."""
    out = Image.new("RGB", image.size, "white")
    out.paste(image.convert("RGB"), (dx, dy))
    return out


def ink_lost(gray: np.ndarray, dx: int, dy: int, dark: int = 128) -> int:
    """How many dark pixels a move of (dx, dy) pushes off the page."""
    h, w = gray.shape
    keep = np.zeros_like(gray, dtype=bool)
    keep[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)] = True
    return int(((gray < dark) & ~keep).sum())


def change(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """1 - cosine between each row of a and the same row of b (rows of length 1): 0 when unchanged."""
    return 1 - (a * b).sum(axis=1)


def rings(values: np.ndarray, rows: int, cols: int, cell: int, up_to: int) -> list[tuple[int, int, float, float]]:
    """The cells 0, 1, ..., up_to cells away from `cell` (across, down or diagonally), and the cells farther:
    (distance, how many, mean value, largest value). The farther cells are given distance up_to + 1."""
    r0, c0 = divmod(cell, cols)
    r, c = np.divmod(np.arange(rows * cols), cols)
    dist = np.minimum(np.maximum(abs(r - r0), abs(c - c0)), up_to + 1)
    return [(d, int((dist == d).sum()), float(values[dist == d].mean()), float(values[dist == d].max()))
            for d in range(up_to + 2) if (dist == d).any()]


def around(cells: list[int], rows: int, cols: int, reach: int = 1) -> list[int]:
    """Every cell at most `reach` cells from one of `cells`, across, down or diagonally."""
    out = []
    for n in range(rows * cols):
        r, c = divmod(n, cols)
        if any(max(abs(r - x // cols), abs(c - x % cols)) <= reach for x in cells):
            out.append(n)
    return out


def rank(scores: dict[int, float], page: int) -> int:
    """The page's place when the pages are sorted by score, best first (1 is the top)."""
    return sorted(scores, key=scores.get, reverse=True).index(page) + 1


def box_holds(cell_box: tuple[int, int, int, int], cw: float, ch: float, box) -> bool:
    """Whether a box given in cells (top, left, bottom, right; bottom and right one past the end), on cells
    cw x ch pixels, contains the pixel box `box` (left, top, right, bottom)."""
    top, left, bottom, right = cell_box
    return left * cw <= box[0] and top * ch <= box[1] and right * cw >= box[2] and bottom * ch >= box[3]


def moves() -> list[tuple[int, int]]:
    """The moves of the page, (x right, y down) in pixels: right 0 to 48 and up 2 to 48, 2 pixels a step, so the
    cell edges (50 by 49.45 pixels apart) fall at every place across a label; then right 6, 10 or 14 and up 4 or 8."""
    return ([(dx, 0) for dx in range(0, 50, 2)] + [(0, -dy) for dy in range(2, 50, 2)]
            + [(dx, dy) for dy in (-4, -8) for dx in (6, 10, 14)])


def ink_per_cell(gray: np.ndarray, box, rows: int, cols: int, dx: int = 0, dy: int = 0,
                 dark: int = 128) -> dict[int, int]:
    """How many of the dark pixels inside `box` fall in each cell once the page is moved by (dx, dy)."""
    h, w = gray.shape
    cw, ch = w / cols, h / rows
    ys, xs = np.nonzero(gray[box[1]:box[3], box[0]:box[2]] < dark)
    out: dict[int, int] = {}
    for x, y in zip(xs + box[0] + dx, ys + box[1] + dy):
        cell = int(y // ch) * cols + int(x // cw)
        out[cell] = out.get(cell, 0) + 1
    return dict(sorted(out.items()))
