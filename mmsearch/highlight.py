"""Showing where: the cells of the cited page that best match the answer's words."""
import re

import numpy as np
from PIL import Image, ImageDraw

from .grid import cell_box
from .model import PageVectors

# Tokens the processor adds to every query; they match every page and say nothing about where.
ADDED = {"Query", ":", "<|endoftext|>", "\\n"}


def split_look_for(answer: str) -> tuple[str, str]:
    """Split off the answer's last line, 'Look for: <words printed on the page>'."""
    m = re.search(r"\n*Look for:\s*(.+?)\s*$", answer)
    if not m:
        return answer.strip(), ""
    return answer[:m.start()].strip(), m.group(1).strip('"')


def cited_pages(answer: str) -> list[int]:
    """The pages an answer cites, like [p200], in order of first mention."""
    pages = []
    for p in re.findall(r"\[p(\d+)\]", answer):
        if int(p) not in pages:
            pages.append(int(p))
    return pages


def matched_cells(query: np.ndarray, tokens: list[str], page: PageVectors) -> list[int]:
    """For each of the words' tokens, the cell it matches best (the cell MaxSim picks for it), without repeats."""
    keep = [i for i, t in enumerate(tokens) if t not in ADDED]
    best = (query[keep] @ page.cells.T).argmax(axis=1)
    # The model's vector at cell i mostly describes the cell to its right, so take the next cell.
    best = np.minimum(best + 1, page.rows * page.cols - 1)
    return list(dict.fromkeys(int(c) for c in best))


def cluster(cells: list[int], cols: int, reach: int = 2) -> list[int]:
    """The largest group of neighbouring cells. Two cells are neighbours when they are at most `reach` cells apart
    across, down or diagonally; a group is every cell linked through neighbours. A stray cell far from the rest
    makes a group of its own, and is dropped."""
    groups = []
    for c in cells:
        r, k = divmod(c, cols)
        near = [g for g in groups if any(max(abs(r - x // cols), abs(k - x % cols)) <= reach for x in g)]
        groups = [g for g in groups if g not in near] + [[c] + [x for g in near for x in g]]
    return max(groups, key=len)


def box_cells(cells: list[int], rows: int, cols: int, pad: int = 1) -> tuple[int, int, int, int]:
    """The box around the largest group of matched cells, in cells: (top, left, bottom, right), bottom and right
    one past the last row and column. The group's top row to bottom row, left column to right column, with `pad`
    cells to spare all round."""
    group = cluster(cells, cols)
    rs, cs = [c // cols for c in group], [c % cols for c in group]
    return (max(0, min(rs) - pad), max(0, min(cs) - pad), min(rows, max(rs) + 1 + pad), min(cols, max(cs) + 1 + pad))


def draw(image: Image.Image, page: PageVectors, cells: list[int], pad: int = 1) -> tuple[Image.Image, Image.Image]:
    """The page with one box around the largest group of matched cells, and a 3x zoom around the box."""
    img = image.convert("RGB")
    w, h = img.size
    cw, ch = w / page.cols, h / page.rows
    top, left, bottom, right = box_cells(cells, page.rows, page.cols, pad)
    ImageDraw.Draw(img).rectangle((left * cw, top * ch, right * cw, bottom * ch), outline=(230, 0, 0), width=6)
    # The zoom: the box with 3 more cells all round, enlarged 3 times.
    crop = img.crop((int(max(0, (left - 3) * cw)), int(max(0, (top - 3) * ch)),
                     int(min(w, (right + 3) * cw)), int(min(h, (bottom + 3) * ch))))
    return img, crop.resize((crop.width * 3, crop.height * 3), Image.LANCZOS)
