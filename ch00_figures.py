"""Draw chapter 0's figures after the batch section: image shapes and their grids, the resize around K7, the
processor's text and its copies, how much each vector of the prompt's 11 text tokens changes, a point and its image, MaxSim of the
question on page 200, and the search tool's result.

uv run ch00_figures.py <out-dir>      (reads data/qdrant, so run uv run ingest.py first; loads ColQwen2 once)
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mmsearch import store
from mmsearch.model import Embedder

HELV = "/System/Library/Fonts/Helvetica.ttc"
MENLO = "/System/Library/Fonts/Menlo.ttc"
INK = (40, 40, 40)
TEXT_TOK = (255, 196, 120)      # the processor's text tokens (as in batch_figures.py)
CELL = (120, 170, 235)          # <|image_pad|>, one per cell
RED = (210, 30, 30)
CORPUS = Path("corpus/apollo-lm")
QUESTION = "Which relay handles a manual start of the descent engine?"


def font(size):
    return ImageFont.truetype(HELV, size)


def mono(size):
    return ImageFont.truetype(MENLO, size)


def text(d, xy, s, size=34, fill=INK, anchor="la"):
    """Helvetica for words, Menlo for anything that contains a token name like <|image_pad|>."""
    f = mono(size - 4) if "<|" in s else font(size)
    d.text(xy, s, font=f, fill=fill, anchor=anchor)


def arrow(d, a, b, width=4, head=18):
    d.line([a, b], fill=INK, width=width)
    v = np.subtract(b, a).astype(float)
    v /= np.linalg.norm(v)
    n = np.array([-v[1], v[0]])
    p1 = np.array(b) - head * v + head * 0.5 * n
    p2 = np.array(b) - head * v - head * 0.5 * n
    d.polygon([tuple(b), tuple(p1), tuple(p2)], fill=INK)


def grid(d, x, y, w, h, cols, rows, fill=(230, 60, 60), width=1):
    for c in range(cols + 1):
        xx = x + c * w / cols
        d.line([(xx, y), (xx, y + h)], fill=fill, width=width)
    for r in range(rows + 1):
        yy = y + r * h / rows
        d.line([(x, yy), (x + w, yy)], fill=fill, width=width)


def shapes(out: Path) -> None:
    """Three images of different shapes, each resized to whole visual tokens: a different grid and token count each."""
    items = [("page 200", "pages/n200.jpg", (1200, 1533), (672, 868), (24, 31)),
             ("chart", "other/chart.png", (1200, 800), (924, 616), (33, 22)),
             ("slide", "other/slide.png", (1280, 720), (1008, 560), (36, 20))]
    s = 0.5
    W = 1300
    H = 40 + sum(int(r[1] * s) + 50 for *_, r, _ in items)
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    y = 30
    for name, key, orig, (rw, rh), (cols, rows) in items:
        w, h = int(rw * s), int(rh * s)
        im = Image.open(CORPUS / key).convert("RGB").resize((rw, rh), Image.BICUBIC).resize((w, h), Image.LANCZOS)
        img.paste(im, (20, y))
        grid(d, 20, y, w, h, cols, rows, fill=(235, 90, 90))
        d.rectangle([20, y, 20 + w, y + h], outline=INK, width=2)
        tx = 580
        text(d, (tx, y + 10), name, 40)
        text(d, (tx, y + 70), f"{orig[0]:,} × {orig[1]:,} pixels")
        text(d, (tx, y + 115), f"resized to {rw:,} × {rh:,}")
        text(d, (tx, y + 160), f"{cols} × {rows} = {cols * rows} visual tokens")
        text(d, (tx, y + 205), f"{cols * rows + 11} tokens")
        y += h + 50
    img.save(out)


def resize_k7(out: Path) -> None:
    """Page 200 before and after the processor's resize, to scale, and the label K7 at both sizes."""
    page = Image.open(CORPUS / "pages/n200.jpg").convert("RGB")
    small = page.resize((672, 868), Image.BICUBIC)  # the processor's size for page 200, bicubic as it resizes
    W, H = 1300, 710
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)

    # Left: the two pages at one scale.
    s = 0.27
    x, y = 20, 100
    big = page.resize((int(1200 * s), int(1533 * s)), Image.LANCZOS)
    img.paste(big, (x, y))
    d.rectangle([x, y, x + big.width, y + big.height], outline=INK, width=2)
    text(d, (x, y - 80), "as scanned")
    text(d, (x, y - 40), "1,200 × 1,533")
    x2 = x + big.width + 40
    sm = page.resize((int(672 * s), int(868 * s)), Image.LANCZOS)
    img.paste(sm, (x2, y))
    d.rectangle([x2, y, x2 + sm.width, y + sm.height], outline=INK, width=2)
    text(d, (x2, y - 80), "resized")
    text(d, (x2, y - 40), "672 × 868")

    # Right: the same piece around K7 at both sizes, enlarged to the same width, one square per pixel.
    box = (440, 280, 540, 330)                      # x 440-540, y 280-330 on the scanned page; K7 is x 484-495
    sx, sy = 672 / 1200, 868 / 1533
    sbox = tuple(round(v) for v in (box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy))
    cw = 560
    rx = W - cw - 20
    for k, (src, b, label) in enumerate([(page, box, "K7 as scanned: 12 × 9 pixels"),
                                         (small, sbox, "K7 resized: about 7 × 5 pixels")]):
        crop = src.crop(b)
        crop = crop.resize((cw, int(cw * crop.height / crop.width)), Image.NEAREST)
        cy = 60 + k * 350
        text(d, (rx, cy - 50), label)
        img.paste(crop, (rx, cy))
        d.rectangle([rx, cy, rx + cw, cy + crop.height], outline=INK, width=2)
    img.save(out)


def template(out: Path) -> None:
    """The processor's one text for every image, and the one <|image_pad|> replaced by one copy per visual token."""
    W, H = 1300, 560
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    x0, x1 = 300, 1280

    def bar(y, segs):
        x = x0
        spans = []
        for w, color, label in segs:
            d.rectangle([x, y, x + w, y + 70], fill=color, outline=INK, width=2)
            text(d, (x + w / 2, y + 35), label, 32, anchor="mm")
            spans.append((x, x + w))
            x += w
        return spans

    # Row 1: the text, the same for every image: 4 tokens, one <|image_pad|>, 7 tokens.
    d.text((20, 22), "visual_prompt", font=mono(30), fill=INK)
    d.text((20, 58), "_prefix,", font=mono(30), fill=INK)
    text(d, (20, 100), "every image", 34)
    top = bar(45, [(170, TEXT_TOK, "4 tokens"), (300, CELL, "<|image_pad|>"), (170, TEXT_TOK, "7 tokens")])
    rows = [("page 200", 744, "24 × 31"), ("chart", 726, "33 × 22")]
    y = 250
    for name, n, g in rows:
        text(d, (20, y + 12), name, 36)
        mid = (x1 - x0) - 340
        spans = bar(y, [(170, TEXT_TOK, "4"), (mid, CELL, f"{n} × <|image_pad|>"), (170, TEXT_TOK, "7")])
        if name == "page 200":
            # The single <|image_pad|> above becomes the long run of copies below.
            d.line([(top[1][0], 115), (spans[1][0], y)], fill=INK, width=3)
            d.line([(top[1][1], 115), (spans[1][1], y)], fill=INK, width=3)
        text(d, (x0, y + 85), f"{g} visual tokens: {n} copies, {n + 11} tokens", 32)
        y += 170
    img.save(out)


def instruction_change(out: Path, vectors: dict) -> None:
    """For each of the 11 text tokens of visual_prompt_prefix, the largest difference in any of its 128 elements across the images."""
    names = ["<|im_start|>", "user", "line break", "<|vision_start|>",
             "<|vision_end|>", "Describe", " the", " image", ".", "<|im_end|>", "<|endoftext|>"]
    idx = [0, 1, 2, 3, -7, -6, -5, -4, -3, -2, -1]
    vals = []
    for i in idx:
        a = np.stack([v[i] for v in vectors.values()])
        vals.append(float((a.max(0) - a.min(0)).max()))
    W, row = 1300, 62
    H = 120 + row * 11 + 40
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    text(d, (20, 20), f"largest difference in any of the 128 elements, across the {len(vectors)} images", 34)
    lx, bx, bw = 20, 420, 640
    top = max(vals)
    for k, (name, i, v) in enumerate(zip(names, idx, vals)):
        y = 100 + k * row + (30 if k >= 4 else 0)
        pos = i if i >= 0 else 755 + i
        label = f"{pos}: {name}" if name.strip() else f"{pos}: {name!r}"
        if name in (" the", " image"):
            label = f"{pos}: ' {name.strip()}'"
        f = mono(30) if ("<|" in name or name.startswith(" ") or name == ".") else font(34)
        d.text((lx, y + 8), label, font=f, fill=INK)
        w = max(2, int(bw * v / top))
        color = (150, 150, 150) if k < 4 else (230, 140, 60)
        d.rectangle([bx, y + 6, bx + w, y + row - 14], fill=color, outline=INK, width=1)
        text(d, (bx + w + 14, y + 8), f"{v:.4f}", 32)
    d.line([(20, 100 + 4 * row + 12), (W - 20, 100 + 4 * row + 12)], fill=(180, 180, 180), width=2)
    img.save(out)
    print("prompt text token differences", [round(v, 4) for v in vals])


def point_figure(out: Path, payload: dict) -> None:
    """Point 200: its id, its vectors and its payload; the object key names the file in storage."""
    W, H = 1300, 720
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    # The point.
    px0, py0, px1, py1 = 20, 20, 860, 700
    d.rectangle([px0, py0, px1, py1], outline=INK, width=3)
    text(d, (px0 + 20, py0 + 15), "Qdrant point", 38)
    text(d, (px0 + 20, py0 + 80), "id: 200", 34)
    text(d, (px0 + 20, py0 + 135), "vectors: 755, of 128 elements each", 34)
    d.line([(px0 + 20, py0 + 200), (px1 - 20, py0 + 200)], fill=(190, 190, 190), width=2)
    text(d, (px0 + 20, py0 + 215), "payload:", 34)
    doc = payload["document"]
    lines = [("page", str(payload["page"])), ("image_key", payload["image_key"]),
             ("document", doc.split(",")[0] + ", …"),
             ("section", payload["section"]),
             ("grid", str(payload["grid"])), ("first_cell", str(payload["first_cell"]))]
    key_y = None
    for k, (name, v) in enumerate(lines):
        y = py0 + 275 + k * 70
        d.text((px0 + 40, y), f"{name}: {v}", font=mono(30), fill=INK)
        if name == "image_key":
            key_y = y + 18
            d.rectangle([px0 + 30, y - 10, px1 - 30, y + 50], outline=RED, width=3)
    # File storage, with the page image.
    sx0 = 930
    text(d, (sx0, 20), "file storage", 38)
    thumb = Image.open(CORPUS / payload["image_key"]).convert("RGB")
    thumb = thumb.resize((300, int(300 * thumb.height / thumb.width)), Image.LANCZOS)
    img.paste(thumb, (sx0 + 20, 140))
    d.rectangle([sx0 + 20, 140, sx0 + 320, 140 + thumb.height], outline=INK, width=2)
    d.text((sx0, 85), payload["image_key"], font=mono(30), fill=INK)
    arrow(d, (px1 - 30, key_y), (sx0 + 15, 300))
    img.save(out)


def maxsim_figure(out: Path, sims: np.ndarray, tokens: list[str]) -> None:
    """Every query vector's cosine with every vector of page 200 (darker is higher), each row's highest marked."""
    n, m = sims.shape
    row = 34
    lx, hx = 20, 300                       # token labels, then the heat map, one column of pixels per page vector
    hw = 755
    vx = hx + hw + 25
    top = 110
    W, H = 1300, top + n * row + 120
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    text(d, (hx, 20), "page 200's 755 vectors", 34)
    text(d, (hx, 62), "0–3", 28)
    text(d, (hx + 4 + 744 / 2, 62), "4–747: the visual tokens", 28, anchor="ma")
    text(d, (hx + hw, 62), "748–754", 28, anchor="ra")
    text(d, (vx, 62), "highest", 30)
    lo, hi = 0.0, 1.0
    heat = np.clip((sims - lo) / (hi - lo), 0, 1)
    pix = (255 - heat * 230).astype(np.uint8)
    strip = Image.fromarray(np.repeat(pix, row, axis=0)).convert("RGB")
    img.paste(strip, (hx, top))
    for r in range(n):
        y = top + r * row
        t = tokens[r]
        label = {"\n": "line break", "\\n": "line break", ":": "colon"}.get(t, t.strip() if t.strip() else t)
        f = mono(24) if "<|" in t else font(30)
        d.text((lx, y + 2), label, font=f, fill=INK)
        b = int(sims[r].argmax())
        d.rectangle([hx + b - 4, y + 2, hx + b + 4, y + row - 3], outline=RED, width=3)
        d.text((vx, y + 2), f"{sims[r].max():.4f}", font=font(30), fill=INK)
    for xx in (hx + 4, hx + 748):
        d.line([(xx, top - 6), (xx, top + n * row + 6)], fill=(60, 110, 200), width=2)
    y = top + n * row + 20
    d.line([(vx, y - 8), (vx + 130, y - 8)], fill=INK, width=2)
    total = sims.max(axis=1).sum()
    text(d, (vx - 20, y + 4), "sum", 30, anchor="ra")
    d.text((vx, y + 4), f"{total:.4f}", font=font(30), fill=INK)
    text(d, (hx, y + 50), "red: each row's highest cosine; darker: higher", 30)
    img.save(out)
    print("MaxSim", round(float(total), 4), n, "query vectors")


def tool_result(out: Path) -> None:
    """The search tool's result for its first query: six items, a label and a page image for each of the 3 pages."""
    pages = [597, 200, 184]
    W, tw = 1300, 330
    th = int(tw * 1533 / 1200)
    H = 60 + 110 + th + 100
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    text(d, (20, 15), "tool result: 6 items, in order", 36)
    for k, p in enumerate(pages):
        x = 40 + k * (tw + 85)
        y = 80
        d.rectangle([x, y, x + tw, y + 80], fill=(245, 245, 245), outline=INK, width=2)
        text(d, (x + tw / 2, y + 40), f"{2 * k + 1}. text: Page {p}:", 34, anchor="mm")
        im = Image.open(CORPUS / f"pages/n{p:03d}.jpg").convert("RGB")
        im = im.resize((tw, int(tw * im.height / im.width)), Image.LANCZOS)
        img.paste(im, (x, y + 110))
        d.rectangle([x, y + 110, x + tw, y + 110 + im.height], outline=INK, width=2)
        text(d, (x + tw / 2, y + 120 + im.height + 10), f"{2 * k + 2}. image: page {p}", 34, anchor="ma")
    img.save(out)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
    out.mkdir(parents=True, exist_ok=True)
    shapes(out / "ch00-shapes.png")
    resize_k7(out / "ch00-resize-k7.png")
    template(out / "ch00-template.png")
    tool_result(out / "ch00-tool-result.png")

    client = store.open_db()
    points, offset = [], None
    while True:
        batch, offset = client.scroll(store.COLLECTION, limit=50, offset=offset, with_vectors=["cells"], with_payload=True)
        points += batch
        if offset is None:
            break
    vectors = {p.id: np.array(p.vector["cells"]) for p in points}
    instruction_change(out / "ch00-instruction-change.png", vectors)
    p200 = next(p for p in points if p.id == 200)
    point_figure(out / "ch00-point.png", p200.payload)

    q, tokens = Embedder().embed_query(QUESTION)
    maxsim_figure(out / "ch00-maxsim.png", q @ vectors[200].T, tokens)
    print(out)
