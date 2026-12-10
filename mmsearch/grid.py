"""Drawing a page's grid of cells."""
from PIL import Image, ImageDraw


def cell_box(index: int, rows: int, cols: int, width: int, height: int) -> tuple[float, float, float, float]:
    """The pixel box (left, top, right, bottom) of cell number `index` on the original page image."""
    row, col = divmod(index, cols)
    cw, ch = width / cols, height / rows
    return (col * cw, row * ch, (col + 1) * cw, (row + 1) * ch)


def draw_grid(image: Image.Image, rows: int, cols: int) -> Image.Image:
    """The page with its rows x cols cells outlined."""
    out = image.convert("RGB")
    d = ImageDraw.Draw(out)
    w, h = out.size
    for r in range(1, rows):
        d.line([(0, r * h / rows), (w, r * h / rows)], fill=(220, 40, 40), width=1)
    for c in range(1, cols):
        d.line([(c * w / cols, 0), (c * w / cols, h)], fill=(220, 40, 40), width=1)
    return out
