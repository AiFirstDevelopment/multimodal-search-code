"""Draw the figures for the book's chapter Essential Tensor Theory, from real data: page 200 and page 67 of the scan
as the model's vectors, [2, 755, 128], read from Qdrant, and the question "Which relay handles a manual start of the
descent engine?" as its 24 vectors, [24, 128], from the model.

With the pages ingested into a Qdrant server (README, "Using a Qdrant server"):

QDRANT_URL=http://localhost:6333 uv run tensor_figures.py <out-dir> [names...]
"""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/Helvetica.ttc"
MONO = "/System/Library/Fonts/Menlo.ttc"
INK = (40, 40, 40)
GRAY = (110, 110, 110)
TEXT_TOK = (255, 196, 120)      # orange: page 67
CELL = (120, 170, 235)          # blue: a visual token; page 200
PAD = (225, 225, 225)           # gray
R, G, B = (235, 120, 120), (120, 200, 130), (120, 150, 235)
SPECIAL = (200, 160, 235)       # purple: a special token
TXT = (255, 228, 190)           # light orange: a text token
LIGHT_BLUE = (200, 222, 250)
LIGHT_ORANGE = (255, 228, 190)
ORDINARY = (250, 225, 140)      # yellow
GHOST = (240, 240, 240)         # a value used as if repeated, not stored
RED = (210, 30, 30)
BLUE = (60, 110, 210)
YELLOW = (255, 230, 0, 150)     # the see-through highlight
W = 1300
A0, A1, A2 = (200, 60, 60), (40, 130, 60), (60, 80, 200)

ROOT = Path(__file__).parent
PAGE_DIR = ROOT / "corpus/apollo-lm/pages"
NUMBERS = (200, 67)             # pages[0] is page 200 of the scan, pages[1] is page 67
QUESTION = "Which relay handles a manual start of the descent engine?"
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
    """A matrix of elements. colors is one color or a function (r, c) -> color. Returns its right and bottom edges."""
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


def label_arrow(d, x0, y0, x1, y1, text, tx, ty, color, f):
    double_arrow(d, x0, y0, x1, y1, color)
    d.text((tx, ty), text, font=f, fill=color)


def frames(out: Path) -> None:
    """An image as 2 identical frames; the temporal patch size is 2, so 1 patch along time."""
    img, d = canvas(470)
    fs = font(30)
    s = 150
    d.rectangle([40, 120, 40 + s, 120 + s], fill=LIGHT_BLUE, outline=INK, width=3)
    text_c(d, 40 + s / 2, 120 + s + 35, "the image", fs)
    arrow(d, 220, 195, 330, 195)
    for k in (1, 0):
        x, y = 350 + k * 80, 130 - k * 60
        d.rectangle([x, y, x + s, y + s], fill=LIGHT_BLUE, outline=INK, width=3)
        text_c(d, x + s / 2 + (25 if k else 0), y + (25 if k else s / 2), f"frame {k + 1}", font(28) if k else fs)
    text_c(d, 420, 120 + s + 35, "2 identical frames", fs)
    arrow(d, 600, 195, 710, 195)
    # one patch 2 frames deep
    x, y, p = 790, 150, 90
    for k in (1, 0):
        d.rectangle([x + k * 30, y - k * 30, x + k * 30 + p, y - k * 30 + p], fill=CELL, outline=INK, width=3)
    d.text((x + p + 50, y - 10), "one patch:", font=fs, fill=INK)
    d.text((x + p + 50, y + 30), "14 × 14 pixels,", font=fs, fill=INK)
    d.text((x + p + 50, y + 70), "2 frames: temporal", font=fs, fill=INK)
    d.text((x + p + 50, y + 110), "patch size 2", font=fs, fill=INK)
    d.text((40, 380), "2 frames ÷ temporal patch size 2 = 1 patch along time", font=font(34), fill=INK)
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
    d.text((40, 270), "2,209,182,336 parameters × bytes per parameter", font=fs, fill=INK)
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


def timing() -> dict:
    """The measured timings, from runs/ch00t-timing.txt."""
    t = {}
    for line in (ROOT / "runs/ch00t-timing.txt").read_text().splitlines():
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
    d.text((40, 20), "the [24, 755] matrix of page 200, two ways", font=f, fill=INK)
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
    """Page 200's batch: four tensors, each with a batch dimension of size 1."""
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
    d.text((340, y + 62), "1 patch along time, 62 down, 48 across", font=fs, fill=INK)
    # pixel_values: 2,976 rows of 1,176 elements, drawn to scale (2.53 : 1)
    px0, py0 = 940, 80
    pw, ph = 230, int(230 * 2976 / 1176)
    if ph > 600:
        pw, ph = int(600 * 1176 / 2976), 600
    d.text((850, 20), "pixel_values", font=mf, fill=INK)
    for k in range(0, ph, 12):
        d.rectangle([px0, py0 + k, px0 + pw, py0 + min(k + 12, ph)], fill=LIGHT_BLUE if (k // 12) % 2 else CELL)
    d.rectangle([px0, py0, px0 + pw, py0 + ph], outline=INK, width=3)
    text_c(d, px0 + pw / 2, py0 + ph + 30, "[1, 2976, 1176]", fs)
    text_c(d, px0 + pw / 2, py0 + ph + 70, "1,176 elements across", fs)
    d.text((px0 + pw + 10, py0 + ph / 2 - 60), "2,976", font=fs, fill=INK)
    d.text((px0 + pw + 10, py0 + ph / 2 - 20), "rows,", font=fs, fill=INK)
    d.text((px0 + pw + 10, py0 + ph / 2 + 20), "one a", font=fs, fill=INK)
    d.text((px0 + pw + 10, py0 + ph / 2 + 60), "patch", font=fs, fill=INK)
    d.text((40, 600), "axis 0 of every tensor: the batch dimension, 1 page", font=f, fill=INK)
    d.text((40, 660), "a batch of 4 pages would give [4, 755], [4, 755],", font=fs, fill=INK)
    d.text((40, 700), "[4, 2976, 1176] and [4, 3]", font=fs, fill=INK)
    img.save(out)


def pixel_row(out: Path) -> None:
    """One row of pixel_values, 1,176 elements, reshaped to [3, 2, 14, 14]: color, frame, down, across."""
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


def mix(color, other, t):
    return tuple(int(a + (b - a) * t) for a, b in zip(color, other))


def shape_text(d, x, y, parts, f):
    """A shape written with each size in its own color: parts are (text, color)."""
    for text, color in parts:
        d.text((x, y), text, font=f, fill=color)
        x += d.textlength(text, font=f)
    return x


# ---- The real data ----

@cache
def embedder():
    from mmsearch.model import Embedder
    return Embedder()


@cache
def real():
    """pages: the vectors of pages 200 and 67 as Qdrant stores them, [2, 755, 128], each of norm 1; query: the
    question's 24 vectors, [24, 128], and its tokens; the K7 position; the prompt's 12 tokens and their ids."""
    from mmsearch import store
    client = store.open_db()
    points = {p.id: p for p in client.retrieve(store.COLLECTION, ids=list(NUMBERS), with_vectors=["cells"],
                                               with_payload=True)}
    pages = np.stack([np.array(points[n].vector["cells"], dtype=np.float32) for n in NUMBERS])
    rows, cols = points[200].payload["grid"]
    first = points[200].payload["first_cell"]
    e = embedder()
    query, tokens = e.embed_query(QUESTION)
    tok = e.processor.tokenizer
    ids = tok(e.processor.visual_prompt_prefix)["input_ids"]
    names = [t.replace("Ġ", " ").replace("Ċ", "\\n") for t in tok.convert_ids_to_tokens(ids)]
    kinds = ["p" if i == e.image_token_id else "s" if i in tok.all_special_ids else "t" for i in ids]
    return SimpleNamespace(pages=pages, query=query.astype(np.float32), tokens=tokens, rows=rows, cols=cols,
                           first=first, k7=first + 6 * cols + 9, prompt=list(zip(names, ids, kinds)))


@cache
def raw_norms():
    """The norm of each of the model's own output vectors for pages 200 and 67, [2, 755], before they are divided
    by it: the model normalizes in bfloat16, which leaves them slightly off 1."""
    import torch
    e = embedder()
    images = [Image.open(PAGE_DIR / f"n{n:03d}.jpg") for n in NUMBERS]
    with torch.no_grad():
        out = e.model(**e.prepare(images)).embeddings
    return out.float().norm(dim=2).cpu().numpy()


def raw():
    """The model's output for both pages in float32, before normalizing: each stored vector times its norm."""
    return real().pages * raw_norms()[..., None]


def sims200():
    """query @ pages[0].T: the [24, 755] matrix of cosine similarities of the question and page 200."""
    r = real()
    return r.query @ r.pages[0].T


# ---- Drawing helpers ----

def page_image(n, size=None):
    im = Image.open(PAGE_DIR / f"n{n:03d}.jpg").convert("RGB")
    return im.resize(size) if size else im


def highlight(img, boxes):
    """A see-through bright yellow highlight over each box; returns a fresh Draw for the image."""
    # Blended over what is under the box, so it shows through; text and lines (dark pixels) are kept as they were.
    base = img.convert("RGBA")
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(over)
    for box in boxes:
        od.rectangle(box, fill=YELLOW)
    blended = Image.alpha_composite(base, over).convert("RGB")
    dark = img.convert("L").point(lambda v: 255 if v < 110 else 0)
    blended.paste(img.convert("RGB"), mask=dark)
    img.paste(blended)
    return ImageDraw.Draw(img)


def vdots(d, cx, cy):
    for k in (-12, 0, 12):
        d.ellipse([cx - 3, cy + k - 3, cx + 3, cy + k + 3], fill=INK)


def note(d, x, y, rows, f=None, step=45):
    f = f or font(30)
    for i, r in enumerate(rows):
        d.text((x, y + i * step), r, font=f, fill=INK)


def fmt(v, nd):
    return f"{v:.{nd}f}"


def tmatrix(d, x, y, rows, cols, color, M=None, cw=104, ch=42, nd=4, f=None, row_labels=True, col_labels=True,
            dots_h=40, ell_w=44):
    """A matrix too large to draw, drawn trimmed. rows and cols list the indices shown, with None where some are
    left out: a row of dots, a column with an ellipsis. color is one color or a function (r, c) -> color; M, if
    given, supplies the values written in the cells. Returns the cells' boxes {(r, c): box}, each shown row's top
    and bottom {r: (y0, y1)}, each shown column's left and right {c: (x0, x1)}, and the right and bottom edges."""
    f = f or font(26)
    lf = font(26)
    boxes, ry, cx, ells = {}, {}, {}, []
    xx = x
    for c in cols:
        w = ell_w if c is None else cw
        if c is None:
            ells.append(xx + w / 2)
        else:
            cx[c] = (xx, xx + w)
            if col_labels:
                text_c(d, xx + w / 2, y - 22, str(c), lf, fill=GRAY)
        xx += w
    right = xx
    yy = y
    for r in rows:
        if r is None:
            for c in cols:
                if c is not None:
                    vdots(d, (cx[c][0] + cx[c][1]) / 2, yy + dots_h / 2)
            yy += dots_h
            continue
        ry[r] = (yy, yy + ch)
        if row_labels:
            s = str(r)
            d.text((x - 14 - d.textlength(s, font=lf), yy + ch / 2 - 16), s, font=lf, fill=GRAY)
        for c in cols:
            if c is None:
                continue
            x0, x1 = cx[c]
            col = color(r, c) if callable(color) else color
            d.rectangle([x0, yy, x1, yy + ch], fill=col, outline=INK, width=2)
            if M is not None:
                text_c(d, (x0 + x1) / 2, yy + ch / 2, fmt(M[r][c], nd), f)
            boxes[(r, c)] = (x0, yy, x1, yy + ch)
        for ex in ells:
            text_c(d, ex, yy + ch / 2, "…", f)
        yy += ch
    return SimpleNamespace(boxes=boxes, ry=ry, cx=cx, right=right, bottom=yy)


def span(t, r0, r1, c0, c1, pad=0):
    """The box from row r0 to row r1 and column c0 to column c1 of a tmatrix, dots and ellipses between included."""
    return (t.cx[c0][0] - pad, t.ry[r0][0] - pad, t.cx[c1][1] + pad, t.ry[r1][1] + pad)


def slab(d, x, y, w, h, n, step, colors, outline=INK):
    """The faces of n stacked slices behind a front face of w x h at (x, y), each step farther back. The caller
    draws the front face."""
    dx, dy = step
    for k in reversed(range(1, n)):
        ox, oy = x + k * dx, y + k * dy
        d.rectangle([ox, oy, ox + w, oy + h], fill=colors[k], outline=outline, width=3)
    d.rectangle([x, y, x + w, y + h], fill="white", outline=outline, width=3)


# ---- The opening: from page 200 to the tensors ----

K = 0.62                        # page 200 drawn at 417 x 538
PX, PY = 60, 90


@cache
def page200():
    """Page 200 at the size the model reads it, 672 x 868 pixels."""
    return page_image(200, (672, 868))


def page_on(img, d, title):
    t = page200().resize((int(672 * K), int(868 * K)))
    img.paste(t, (PX, PY))
    d.rectangle([PX, PY, PX + t.width, PY + t.height], outline=INK, width=2)
    d.text((PX, 35), title, font=font(32), fill=INK)
    return t


def lines(d, step, color, width):
    for c in range(0, 673, step):
        d.line([(PX + c * K, PY), (PX + c * K, PY + 868 * K)], fill=color, width=width)
    for r in range(0, 869, step):
        d.line([(PX, PY + r * K), (PX + 672 * K, PY + r * K)], fill=color, width=width)


def read_fig(out: Path) -> None:
    """Page 200 at the size the model reads it."""
    img, d = canvas(730)
    t = page_on(img, d, "page 200, as the model reads it")
    double_arrow(d, PX, PY + t.height + 25, PX + t.width, PY + t.height + 25)
    text_c(d, PX + t.width / 2, PY + t.height + 55, "672 pixels", font(26))
    double_arrow(d, PX + t.width + 25, PY, PX + t.width + 25, PY + t.height)
    d.text((PX + t.width + 40, PY + t.height / 2 - 15), "868 pixels", font=font(26), fill=INK)
    note(d, 680, 250, ["The scan is resized to", "672 × 868 pixels before", "the model reads it."])
    img.save(out)


def patches_fig(out: Path) -> None:
    """Page 200 split into 14 x 14-pixel image patches, and one patch enlarged."""
    img, d = canvas(680)
    page = page200()
    page_on(img, d, "page 200, split into image patches")
    lines(d, 14, BLUE, 1)
    x0, y0 = 9 * 28 + 14, 6 * 28          # the top-right patch of K7's visual token
    d.rectangle([PX + x0 * K, PY + y0 * K, PX + (x0 + 14) * K, PY + (y0 + 14) * K], outline=RED, width=3)
    z = 16
    zx, zy = 760, 330
    img.paste(page.crop((x0, y0, x0 + 14, y0 + 14)).resize((14 * z, 14 * z), Image.NEAREST), (zx, zy))
    for i in range(15):
        d.line([(zx + i * z, zy), (zx + i * z, zy + 14 * z)], fill=(200, 200, 200), width=1)
        d.line([(zx, zy + i * z), (zx + 14 * z, zy + i * z)], fill=(200, 200, 200), width=1)
    d.rectangle([zx, zy, zx + 14 * z, zy + 14 * z], outline=RED, width=4)
    d.line([(PX + (x0 + 14) * K, PY + y0 * K), (zx, zy)], fill=RED, width=1)
    d.line([(PX + (x0 + 14) * K, PY + (y0 + 14) * K), (zx, zy + 14 * z)], fill=RED, width=1)
    text_c(d, zx + 7 * z, zy + 14 * z + 30, "one image patch: 14 × 14 pixels", font(26))
    note(d, 680, 100, ["48 patches across, 62 down:", "2,976 image patches"])
    img.save(out)


def merge_fig(out: Path) -> None:
    """K7's visual token: its 4 image patches, and the 28 x 28 pixels they make."""
    img, d = canvas(520)
    page = page200()
    d.text((60, 35), "4 image patches, 2 across and 2 down, make one visual token", font=font(32), fill=INK)
    x0, y0, z = 9 * 28, 6 * 28, 9
    gap = 24
    sx, sy = 80, 130
    for pr in range(2):
        for pc in range(2):
            px, py = x0 + pc * 14, y0 + pr * 14
            ox, oy = sx + pc * (14 * z + gap), sy + pr * (14 * z + gap)
            img.paste(page.crop((px, py, px + 14, py + 14)).resize((14 * z, 14 * z), Image.NEAREST), (ox, oy))
            d.rectangle([ox, oy, ox + 14 * z, oy + 14 * z], outline=BLUE, width=3)
    arrow(d, sx + 28 * z + gap + 40, sy + 14 * z, sx + 28 * z + gap + 180, sy + 14 * z)
    tx = sx + 28 * z + gap + 220
    img.paste(page.crop((x0, y0, x0 + 28, y0 + 28)).resize((28 * z, 28 * z), Image.NEAREST), (tx, sy + gap // 2))
    d.rectangle([tx, sy + gap / 2, tx + 28 * z, sy + gap / 2 + 28 * z], outline=RED, width=5)
    text_c(d, tx + 14 * z, sy + 28 * z + gap + 35, "28 × 28 pixels", font(26))
    img.save(out)


def visual_tokens_fig(out: Path) -> None:
    """Page 200 as 31 rows of 24 visual tokens, K7's highlighted."""
    img, d = canvas(680)
    page_on(img, d, "page 200, as visual tokens")
    lines(d, 28, RED, 1)
    x0, y0 = 9 * 28, 6 * 28
    bx0, by0, bx1, by1 = PX + x0 * K, PY + y0 * K, PX + (x0 + 28) * K, PY + (y0 + 28) * K
    d = highlight(img, [[bx0, by0, bx1, by1]])
    note(d, 680, 170, ["K7's visual token,", "row 6, column 9"])
    arrow(d, 670, (by0 + by1) / 2, bx1 + 6, (by0 + by1) / 2)
    note(d, 680, 380, ["24 visual tokens across,", "31 down: 744 visual tokens"])
    img.save(out)


def order_fig(out: Path) -> None:
    """The visual tokens around K7, each with its index, row by row from 0."""
    img, d = canvas(600)
    d.text((60, 35), "the visual tokens in order, row by row, indexed from 0", font=font(32), fill=INK)
    z = 3.6
    c0, r0, cols, rows = 7, 5, 6, 3
    crop = page200().crop((c0 * 28, r0 * 28, (c0 + cols) * 28, (r0 + rows) * 28))
    crop = crop.resize((int(cols * 28 * z), int(rows * 28 * z)))
    zx, zy = 110, 130
    img.paste(crop, (zx, zy))
    s = 28 * z
    d = highlight(img, [[zx + 2 * s, zy + s, zx + 3 * s, zy + 2 * s]])
    for c in range(cols + 1):
        d.line([(zx + c * s, zy), (zx + c * s, zy + rows * s)], fill=RED, width=2)
    for r in range(rows + 1):
        d.line([(zx, zy + r * s), (zx + cols * s, zy + r * s)], fill=RED, width=2)
    for r in range(rows):
        text_c(d, zx - 45, zy + r * s + s / 2, f"row {r0 + r}", font(22), fill=GRAY)
        for c in range(cols):
            n = (r0 + r) * 24 + c0 + c
            d.rectangle([zx + c * s + 4, zy + r * s + 4, zx + c * s + 56, zy + r * s + 32], fill=(255, 255, 255))
            d.text((zx + c * s + 7, zy + r * s + 5), str(n), font=font(24), fill=RED)
    for c in range(cols):
        text_c(d, zx + c * s + s / 2, zy - 18, f"col {c0 + c}", font(20), fill=GRAY)
    text_c(d, zx + cols * s / 2, zy + rows * s + 35, "the visual tokens around K7 on page 200", font(24), fill=GRAY)
    note(d, 880, 140, ["24 visual tokens a row:", "row 0 is 0 to 23,", "row 1 is 24 to 47, ...", "",
                       "K7's visual token: 153"], f=font(28))
    arrow(d, 870, 340, zx + 3 * s + 6, zy + 1.5 * s)
    img.save(out)


PROMPT_COLOR = {"s": SPECIAL, "t": TXT, "p": SPECIAL}


def legend(d, x, y, items=None):
    items = items or [(SPECIAL, "special token"), (TXT, "text token")]
    for i, (col, lab) in enumerate(items):
        d.rectangle([x, y + i * 45, x + 34, y + i * 45 + 30], fill=col, outline=INK, width=2)
        d.text((x + 48, y + i * 45), lab, font=font(26), fill=INK)


def chips(d, x, y, items, f, ids=False, gap=8, maxx=W - 40, rowh=110):
    """Tokens drawn as boxes in a row, wrapping; returns their boxes."""
    boxes = []
    for lab, tid, kind in items:
        w = d.textlength(lab, font=f) + 20
        if x + w > maxx:
            x, y = 60, y + rowh
        d.rectangle([x, y, x + w, y + 44], fill=PROMPT_COLOR[kind], outline=INK, width=2)
        d.text((x + 10, y + 9), lab, font=f, fill=INK)
        if ids:
            text_c(d, x + w / 2, y + 66, str(tid), font(20), fill=GRAY)
        boxes.append((x, y, x + w, y + 44))
        x += w + gap
    return boxes


def prompt_fig(out: Path) -> None:
    """The processor's prompt around every page image: special tokens and text tokens."""
    img, d = canvas(470)
    d.text((60, 35), "the prompt the processor puts around every page image", font=font(32), fill=INK)
    f = mono(24)
    x, y = 60, 130
    for lab, tid, kind in real().prompt:
        w = d.textlength(lab, font=f) + 6
        if x + w > W - 40:
            x, y = 60, y + 70
        d.rectangle([x, y, x + w, y + 44], fill=PROMPT_COLOR[kind])
        d.text((x + 3, y + 9), lab, font=f, fill=INK)
        if kind == "p":
            pb = (x, y, x + w, y + 44)
        x += w
    d = highlight(img, [list(pb)])
    d.text((pb[0], pb[3] + 70), "stands in for the image", font=font(26), fill=INK)
    arrow(d, pb[0] + 60, pb[3] + 65, pb[0] + 60, pb[3] + 8)
    d.text((pb[0] + 3, pb[1] + 9), "<|image_pad|>", font=f, fill=INK)
    d.text((960, 235), "a fixed instruction,", font=font(26), fill=INK)
    d.text((960, 270), "the same on every page", font=font(26), fill=INK)
    arrow(d, 1110, 230, 1110, 182)
    legend(d, 60, 330)
    img.save(out)


def prompt_lines_fig(out: Path) -> None:
    """The same prompt, one part per line, with what each part marks."""
    img, d = canvas(760)
    d.text((60, 35), "the same prompt, one part per line", font=font(32), fill=INK)
    f = mono(26)
    p = {lab.strip(): (lab, kind) for lab, _, kind in real().prompt}
    part = lambda *names: [p[n] for n in names]
    rows = [(0, part("<|im_start|>", "user", "\\n"), "the message starts; it is from the user"),
            (1, part("<|vision_start|>"), "the image starts"),
            (2, part("<|image_pad|>"), "stands in for the image"),
            (1, part("<|vision_end|>"), "the image ends"),
            (1, part("Describe", "the", "image", "."), "a fixed instruction"),
            (0, part("<|im_end|>"), "the message ends"),
            (0, part("<|endoftext|>"), "the text ends")]
    y = 120
    for ind, parts, what in rows:
        x = 80 + ind * 70
        for lab, kind in parts:
            w = d.textlength(lab, font=f) + 8
            d.rectangle([x, y, x + w, y + 48], fill=PROMPT_COLOR[kind])
            d.text((x + 4, y + 9), lab, font=f, fill=INK)
            x += w
        d.text((760, y + 8), what, font=font(26), fill=INK)
        y += 72
    legend(d, 80, 650)
    d.text((560, 640), "The model learned these special tokens in training.", font=font(24), fill=INK)
    x = 560
    for text, fnt, ty in (("There is no start-of-text token: ", font(24), 685), ("<|im_start|>", mono(22), 688),
                          (" opens the text.", font(24), 685)):
        d.text((x, ty), text, font=fnt, fill=INK)
        x += d.textlength(text, font=fnt)
    img.save(out)


def prompt_ids_fig(out: Path) -> None:
    """The tokenizer splits the prompt into 12 tokens, each with its id."""
    img, d = canvas(430)
    d.text((60, 35), "the tokenizer splits the prompt into 12 tokens, each an id", font=font(32), fill=INK)
    chips(d, 60, 120, real().prompt, mono(24), ids=True)
    legend(d, 820, 320)
    img.save(out)


def positions_fig(out: Path) -> None:
    """<|image_pad|> becomes 744 visual tokens: the 755 positions of page 200's input."""
    img, d = canvas(680)
    d.text((60, 38), "<|image_pad|>", font=mono(30), fill=INK)
    d.text((60 + d.textlength("<|image_pad|>", font=mono(30)) + 12, 35), "becomes 744 copies, one per visual token",
           font=font(32), fill=INK)
    f = mono(22)
    prompt = real().prompt
    pad = [k for _, _, k in prompt].index("p")
    b1 = chips(d, 60, 130, prompt[:pad], f, gap=4)
    x = b1[-1][2] + 4
    w = 250
    d.rectangle([x, 130, x + w, 174], fill=CELL, outline=INK, width=2)
    text_c(d, x + w / 2, 152, "744 visual tokens", font(24))
    pad_box = (x, 130, x + w, 174)
    b2 = chips(d, x + w + 4, 130, prompt[pad + 1:], f, gap=4, rowh=150)
    allb = b1 + [pad_box] + b2
    labels = [str(i) for i in range(pad)] + [f"{pad} … {pad + 743}"] + \
             [str(pad + 744 + i) for i in range(len(prompt) - pad - 1)]
    for (bx0, by0, bx1, by1), pos in zip(allb, labels):
        text_c(d, (bx0 + bx1) / 2, by1 + 22, pos, font(20), fill=GRAY)
    t = page200().resize((150, 194))
    tx = pad_box[0] + w / 2 - 75
    img.paste(t, (int(tx), 390))
    k = 150 / 672
    for c in range(0, 673, 28):
        d.line([(tx + c * k, 390), (tx + c * k, 390 + 194)], fill=RED, width=1)
    for r in range(0, 869, 28):
        d.line([(tx, 390 + r * k), (tx + 150, 390 + r * k)], fill=RED, width=1)
    arrow(d, tx + 75, 385, (pad_box[0] + pad_box[2]) / 2, 205)
    n_s = sum(k == "s" for _, _, k in prompt)
    n_t = sum(k == "t" for _, _, k in prompt)
    d.text((60, 620), f"755 positions: 744 visual tokens, {n_s} special tokens, {n_t} text tokens", font=font(26),
           fill=INK)
    legend(d, 960, 400, [(SPECIAL, "special token"), (TXT, "text token"), (CELL, "visual token")])
    img.save(out)


def vector_fig(out: Path) -> None:
    """K7's visual token becomes one vector of 128 values, at position 157."""
    r = real()
    v = r.pages[0, r.k7]
    img, d = canvas(600)
    fl, fn = font(28), font(30)
    page = page_image(200)
    sx, sy = page.width / 24, page.height / 31          # one visual token, in the scan's pixels
    box = (int(9 * sx), int(6 * sy), int(10 * sx), int(7 * sy))
    tw = 260
    t = page.resize((tw, int(page.height * tw / page.width)))
    k = tw / page.width
    img.paste(t, (60, 90))
    d.text((60, 40), "page 200", font=font(32), fill=INK)
    d = highlight(img, [[60 + box[0] * k, 90 + box[1] * k, 60 + box[2] * k, 90 + box[3] * k]])
    sq = page.crop(box).resize((180, int(180 * (box[3] - box[1]) / (box[2] - box[0]))))
    qx, qy = 400, 150
    img.paste(sq, (qx, qy))
    d.rectangle([qx, qy, qx + sq.width, qy + sq.height], outline=RED, width=4)
    d.line([(60 + box[2] * k, 90 + box[1] * k), (qx, qy)], fill=RED, width=2)
    d.line([(60 + box[2] * k, 90 + box[3] * k), (qx, qy + sq.height)], fill=RED, width=2)
    d.text((qx, qy - 45), "K7's visual token", font=fl, fill=INK)
    cy = qy + sq.height / 2
    arrow(d, qx + sq.width + 10, cy, qx + sq.width + 60, cy)
    mx = qx + sq.width + 70
    d.rounded_rectangle([mx, cy - 50, mx + 190, cy + 50], 14, fill=(235, 235, 235), outline=INK, width=2)
    text_c(d, mx + 95, cy, "the model", fn)
    arrow(d, mx + 95, cy + 55, mx + 95, 380)
    vals = [f"{x:.3f}" for x in v[:4]] + ["…"] + [f"{x:.3f}" for x in v[-2:]]
    idx = ["0", "1", "2", "3", "", "126", "127"]
    x, y = 400, 390
    for val, i in zip(vals, idx):
        w = 50 if val == "…" else 100
        if val != "…":
            d.rectangle([x, y, x + w, y + 54], fill=CELL, outline=INK, width=2)
        text_c(d, x + w / 2, y + 27, val, font(24))
        text_c(d, x + w / 2, y + 80, i, font(22), fill=GRAY)
        x += w
    d.text((x + 20, y + 10), "128 values", font=fl, fill=INK)
    note(d, 60, 500, [f"position {r.k7}: index {r.k7 - r.first} among the visual tokens,",
                      f"plus the {r.first} prompt tokens before them"], f=font(28), step=40)
    img.save(out)


def row_cells(d, x, y, vec, color, cw=100, h=42, f=None):
    """A vector drawn as its first 3 values, an ellipsis and its last value. Returns the right edge."""
    f = f or font(26)
    parts = [f"{v:.3f}" for v in vec[:3]] + ["…"] + [f"{v:.3f}" for v in vec[-1:]]
    for v in parts:
        w = 40 if v == "…" else cw
        if v != "…":
            d.rectangle([x, y, x + w, y + h], fill=color, outline=INK, width=2)
        text_c(d, x + w / 2, y + h / 2, v, f)
        x += w
    return x


def matrix_fig(out: Path) -> None:
    """Page 200 as a matrix: one row of 128 values per position, 755 rows."""
    r = real()
    v = r.pages[0]
    img, d = canvas(620)
    fl = font(26)
    d.text((60, 30), "page 200: one vector per position, one row each", font=font(32), fill=INK)
    names = {i: lab for i, (lab, _, _) in enumerate(r.prompt[:r.first])}
    last = r.first + r.rows * r.cols
    rows = [(0, names[0], SPECIAL, True), (r.first, "visual token 0", CELL, False),
            (r.k7, f"visual token {r.k7 - r.first}, K7's", CELL, False),
            (last - 1, f"visual token {last - 1 - r.first}", CELL, False),
            (754, r.prompt[-1][0], SPECIAL, True)]
    y, xl, xr = 120, 60, 560
    d.text((xl, 80), "position", font=fl, fill=GRAY)
    for k, (i, label, color, is_mono) in enumerate(rows):
        if k:
            vdots(d, xr + 150, y + 18)
            y += 40
        d.text((xl, y + 8), f"{i}", font=fl, fill=GRAY)
        d.text((xl + 80, y + 8), label, font=mono(24) if is_mono else fl, fill=INK)
        row_cells(d, xr, y, v[i], color)
        y += 50
    d.text((xr, y + 25), "a matrix of shape [755, 128]", font=mono(28), fill=INK)
    legend(d, 1010, 120, [(SPECIAL, "special token"), (CELL, "visual token")])
    img.save(out)


def pages_fig(out: Path) -> None:
    """Two pages' matrices stack into one tensor of shape [2, 755, 128]."""
    img, d = canvas(560)
    ft, fl = font(30), font(26)
    for p, (n, edge) in enumerate([(200, (40, 100, 200)), (67, (230, 140, 30))]):
        x = 60 + p * 300
        page = page_image(n)
        t = page.resize((150, int(page.height * 150 / page.width)))
        img.paste(t, (x, 80))
        d.rectangle([x, 80, x + t.width, 80 + t.height], outline=edge, width=4)
        text_c(d, x + 75, 50, f"page {n}", ft)
        d.text((x, 80 + t.height + 20), "[755, 128]", font=mono(26), fill=INK)
    arrow(d, 600, 230, 720, 230)
    d.text((605, 245), "stacked", font=fl, fill=INK)
    bx, by, cw, ch = 820, 200, 300, 200
    off = 50
    for k, color in ((1, TEXT_TOK), (0, CELL)):
        ox, oy = bx + k * off, by - k * off
        d.rectangle([ox, oy, ox + cw, oy + ch], fill=color, outline=INK, width=3)
    text_c(d, bx + cw / 2, by + ch / 2, "page 200", ft)
    text_c(d, bx + off + cw / 2 + 60, by - off + 25, "page 67", fl)
    d.text((bx - 40, by + ch + 40), "pages: [2, 755, 128]", font=mono(28), fill=INK)
    img.save(out)


def question_tokens_fig(out: Path) -> None:
    """The question as the processor gives it to the model: 24 tokens."""
    img, d = canvas(430)
    d.text((60, 35), "the question, as 24 tokens", font=font(32), fill=INK)
    x, y = 60, 110
    for i, t in enumerate(real().tokens):
        w = d.textlength(t, font=mono(22)) + 20
        if x + w > W - 40:
            x, y = 60, y + 80
        d.rectangle([x, y, x + w, y + 40], fill=(240, 235, 250), outline=INK, width=2)
        d.text((x + 10, y + 8), t, font=mono(22), fill=INK)
        text_c(d, x + w / 2, y + 58, str(i), font(18), fill=GRAY)
        x += w + 8
    d.text((60, 370), f"\"{QUESTION}\"", font=font(26), fill=GRAY)
    img.save(out)


def query_fig(out: Path) -> None:
    """The question's 24 tokens, one vector each: query, [24, 128]."""
    r = real()
    img, d = canvas(780)
    d.text((60, 30), "the question's 24 tokens, one vector each", font=font(32), fill=INK)
    show = [0, 1, 2, 3, 7, 11, 12, 13, 23]
    y, prev = 130, None
    for i in show:
        if prev is not None and i - prev > 1:
            vdots(d, 640, y + 16)
            y += 40
        name = r.tokens[i]
        d.text((60, y + 8), f"{i}", font=font(26), fill=GRAY)
        d.text((120, y + 8), name, font=mono(24), fill=INK)
        row_cells(d, 430, y, r.query[i], SPECIAL if name.startswith("<|") else TXT)
        y += 50
        prev = i
    d.text((430, y + 25), "query: shape [24, 128]", font=mono(28), fill=INK)
    legend(d, 1010, 130)
    img.save(out)


# ---- What a tensor is, and reading its shape ----

VR = [0, 1, None, 754]                 # rows shown of a page's [755, 128] matrix
VC = [0, 1, None, 127]                 # columns shown of it
IR = [0, None, 3, 4, None, 157, None, 747, 748, None, 754]   # rows shown where indexing picks them
QR = [0, 1, 2, 3, None, 23]            # rows shown of the query


def heading(d, x, y, text, f=None):
    d.text((x, y), text, font=f or mono(32), fill=INK)


def dims(out: Path) -> None:
    """A scalar, a vector and a matrix from page 200: 0, 1 and 2 axes."""
    r = real()
    P = r.pages
    img, d = canvas(470)
    f, fs = font(36), font(30)
    d.text((40, 20), "scalar", font=f, fill=INK)
    d.rectangle([60, 170, 164, 212], fill=CELL, outline=INK, width=2)
    text_c(d, 112, 191, fmt(P[0, r.k7, 0], 4), font(26))
    d.text((40, 400), "0 axes", font=f, fill=INK)

    d.text((250, 20), "vector", font=f, fill=INK)
    t = tmatrix(d, 250, 170, [0], [0, 1, 2, None, 127], CELL, M=[P[0, r.k7]], row_labels=False)
    label_arrow(d, 260, 250, t.right - 10, 250, "axis 0", 400, 265, A0, fs)
    d.text((250, 400), "1 axis", font=f, fill=INK)

    mx, my = 820, 130
    d.text((780, 20), "matrix", font=f, fill=INK)
    t = tmatrix(d, mx, my, VR, VC, CELL, M=P[0])
    label_arrow(d, t.right + 20, my, t.right + 20, t.bottom, "axis 0", t.right + 30, my + 60, A0, fs)
    label_arrow(d, mx, t.bottom + 25, t.right, t.bottom + 25, "axis 1", mx + 120, t.bottom + 40, A1, fs)
    d.text((780, 400), "2 axes", font=f, fill=INK)
    img.save(out)


def shape_fig(out: Path) -> None:
    """The shape: K7's vector, [128], and page 200, [755, 128]."""
    img, d = canvas(470)
    fs = font(30)
    d.text((60, 40), "K7's vector", font=fs, fill=INK)
    d.rectangle([60, 130, 560, 180], fill=CELL, outline=INK, width=2)
    label_arrow(d, 60, 205, 560, 205, "axis 0: 128", 240, 220, A0, fs)
    d.text((60, 380), "shape [128]", font=mono(36), fill=INK)

    mx, my, mw, mh = 860, 90, 300, 210
    d.text((mx, 40), "page 200", font=fs, fill=INK)
    d.rectangle([mx, my, mx + mw, my + mh], fill=CELL, outline=INK, width=2)
    label_arrow(d, mx - 30, my, mx - 30, my + mh, "axis 0: 755", mx - 210, my + mh / 2 - 15, A0, fs)
    label_arrow(d, mx, my + mh + 25, mx + mw, my + mh + 25, "axis 1: 128", mx + 70, my + mh + 40, A1, fs)
    shape_text(d, mx - 60, 380, [("shape [", INK), ("755", A0), (", ", INK), ("128", A1), ("]", INK)], mono(36))
    img.save(out)


def scalar_shape(out: Path) -> None:
    """A scalar: no axes, so its shape lists no sizes."""
    r = real()
    img, d = canvas(220)
    d.rectangle([60, 70, 180, 120], fill=CELL, outline=INK, width=2)
    text_c(d, 120, 95, fmt(r.pages[0, r.k7, 0], 4), font(28))
    d.text((220, 60), "scalar: no axes, no sizes to list", font=font(34), fill=INK)
    d.text((220, 115), "shape [ ]", font=mono(36), fill=INK)
    img.save(out)


def numel(out: Path) -> None:
    """The number of elements of pages: 2 × 755 × 128."""
    img, d = canvas(420)
    bx, by, bw, bh = 80, 120, 300, 200
    slab(d, bx, by, bw, bh, 2, (60, -60), [CELL, TEXT_TOK])
    d.rectangle([bx, by, bx + bw, by + bh], fill=CELL, outline=INK, width=3)
    text_c(d, bx + bw / 2, by + bh / 2, "page 200", font(30))
    text_c(d, bx + 60 + bw - 70, by - 35, "page 67", font(28))
    d.text((560, 140), "shape [2, 755, 128]", font=mono(34), fill=INK)
    d.text((560, 210), "2 × 755 × 128 = 193,280 elements", font=font(36), fill=INK)
    img.save(out)


def block_front(d, x, y, rows, cols, M=None, back=TEXT_TOK, front=CELL, step=(70, -60), cw=104, ch=42,
                color=None, row_labels=True, col_labels=False):
    """A [2, ...] block: page 200's matrix as the front face, trimmed, page 67's slice behind it."""
    t0 = tmatrix(ImageDraw.Draw(Image.new("RGB", (1, 1))), x, y, rows, cols, front, cw=cw, ch=ch,
                 row_labels=False, col_labels=False)
    w, h = t0.right - x, t0.bottom - y
    slab(d, x, y, w, h, 2, step, [front, back])
    return tmatrix(d, x, y, rows, cols, color or front, M=M, cw=cw, ch=ch, row_labels=row_labels,
                   col_labels=col_labels)


def block_axes(out: Path) -> None:
    """pages as a block, each axis labeled by what it picks."""
    P = real().pages
    img, d = canvas(640)
    fs = font(30)
    x, y = 380, 230
    t = block_front(d, x, y, VR, [0, 1, 2, None, 127], M=P[0])
    dx, dy = 70, -60
    double_arrow(d, x - 20, y - 20, x - 20 + dx, y - 20 + dy, A0)
    d.text((80, y - 150), "axis 0, size 2:", font=fs, fill=A0)
    d.text((80, y - 110), "which page?", font=fs, fill=A0)
    d.text((t.right + dx + 20, y + dy + 10), "page 67", font=fs, fill=(170, 95, 10))
    d.text((t.right + 20, t.bottom - 20), "page 200", font=fs, fill=(40, 100, 200))
    double_arrow(d, x - 90, y + 10, x - 90, t.bottom - 10, A1)
    d.text((80, y + 30), "axis 1,", font=fs, fill=A1)
    d.text((80, y + 70), "size 755:", font=fs, fill=A1)
    d.text((80, y + 110), "which", font=fs, fill=A1)
    d.text((80, y + 150), "position?", font=fs, fill=A1)
    double_arrow(d, x + 10, t.bottom + 30, t.right - 10, t.bottom + 30, A2)
    d.text((x, t.bottom + 50), "axis 2, size 128: which element?", font=fs, fill=A2)
    shape_text(d, 80, 550, [("shape [", INK), ("2", A0), (", ", INK), ("755", A1), (", ", INK), ("128", A2),
                            ("]", INK)], mono(44))
    img.save(out)


def batch_axis(out: Path) -> None:
    """The batch dimension: pages has one of size 2; one page alone, size 1; the query has none."""
    img, d = canvas(470)
    f, fs = font(34), font(30)
    d.text((40, 20), "pages: [2, 755, 128]", font=mono(30), fill=INK)
    for p, (name, col) in enumerate([("page 200", CELL), ("page 67", TEXT_TOK)]):
        x = 40 + p * 210
        d.rectangle([x, 100, x + 180, 260], fill=col, outline=INK, width=2)
        text_c(d, x + 90, 180, name, fs)
    label_arrow(d, 130, 290, 340, 290, "batch dimension: 2", 60, 310, A0, fs)
    x = 470
    d.text((x, 20), "one page: [1, 755, 128]", font=mono(30), fill=INK)
    d.rectangle([x, 100, x + 180, 260], fill=CELL, outline=INK, width=2)
    text_c(d, x + 90, 180, "page 200", fs)
    d.text((x, 310), "batch dimension: 1", font=fs, fill=A0)
    x = 960
    d.text((x, 20), "query: [24, 128]", font=mono(30), fill=INK)
    d.rectangle([x, 140, x + 180, 200], fill=(240, 235, 250), outline=INK, width=2)
    text_c(d, x + 90, 170, "the question", font(26))
    d.text((x, 310), "no batch dimension", font=fs, fill=INK)
    d.text((40, 400), "the batch dimension is axis 0, one entry per input", font=f, fill=INK)
    img.save(out)


def axis_ops(out: Path) -> None:
    """Indexing answers an axis's question; a reduction answers it over all entries. Both remove the axis."""
    img, d = canvas(560)
    f, fs = font(34), font(30)
    mf = mono(34)
    rows = [("pages[0]", [("[", 0), ("2", 1), (", 755, 128]", 0)], "[755, 128]",
             "which page? answered: page 200"),
            ("pages[0, 157]", [("[", 0), ("2", 1), (", ", 0), ("755", 1), (", 128]", 0)], "[128]",
             "which page? page 200. which position? 157"),
            ("pages.max(dim=1)", [("[2, ", 0), ("755", 1), (", 128]", 0)], "[2, 128]",
             "which position? the highest, over all 755"),
            ("pages.sum(dim=0)", [("[", 0), ("2", 1), (", 755, 128]", 0)], "[755, 128]",
             "which page? added over both")]
    d.text((40, 20), "indexing", font=f, fill=INK)
    d.text((40, 290), "reduction along an axis", font=f, fill=INK)
    for k, (expr, parts, after, why) in enumerate(rows):
        y = 75 + k * 115 + (55 if k >= 2 else 0)
        d.text((40, y), expr, font=mono(30), fill=INK)
        x = crossed(d, 400, y - 4, parts, mf)
        arrow(d, x + 20, y + 18, x + 90, y + 18)
        d.text((x + 105, y - 4), after, font=mf, fill=INK)
        d.text((400, y + 45), why, font=fs, fill=A0)
    img.save(out)


def storage(out: Path) -> None:
    """pages in memory: its 193,280 elements in one row, and the steps (strides) between them."""
    P = real().pages
    img, d = canvas(560)
    fs = font(30)
    d.text((40, 20), "pages in memory: 193,280 elements of one dtype, one after another", font=font(32), fill=INK)
    cells = [(0, P[0, 0, 0], CELL), (1, P[0, 0, 1], CELL), None, (127, P[0, 0, 127], CELL),
             (128, P[0, 1, 0], LIGHT_BLUE), None, (96640, P[1, 0, 0], TEXT_TOK), None]
    x, y, cw = 40, 150, 108
    where = {}
    for c in cells:
        if c is None:
            text_c(d, x + 25, y + 22, "…", font(28))
            x += 50
            continue
        off, v, col = c
        d.rectangle([x, y, x + cw, y + 44], fill=col, outline=INK, width=2)
        text_c(d, x + cw / 2, y + 22, fmt(v, 4), font(26))
        text_c(d, x + cw / 2, y + 70, f"{off:,}", font(26), fill=GRAY)
        where[off] = x
        x += cw
    d.text((where[0], y - 50), "page 200, position 0", font=font(26), fill=INK)
    d.text((where[128], y + 100), "position 1", font=font(26), fill=INK)
    d.text((where[96640] - 30, y - 50), "page 67, position 0", font=font(26), fill=INK)
    d.text((40, 320), "pages.stride() = (96640, 128, 1): the steps through memory", font=mono(28), fill=INK)
    for k, (step, what, col) in enumerate([("96,640 elements (755 × 128)", "next page", A0),
                                           ("128 elements", "next position", A1), ("1 element", "next element", A2)]):
        d.text((40, 380 + k * 50), f"axis {k}: {step} ahead = the {what}", font=fs, fill=col)
    img.save(out)


# ---- Indexing ----

def block_index(out: Path) -> None:
    """pages[0]: indexing axis 0 cuts page 200 out of the block; axis 0 leaves the shape."""
    P = real().pages
    img, d = canvas(620)
    fs = font(30)
    d.text((40, 20), "pages[0]", font=mono(36), fill=INK)
    x, y = 110, 250
    t = block_front(d, x, y, VR, VC, M=P[0])
    d = highlight(img, [(x, y, t.right, t.bottom)])
    d.text((x + 120, t.bottom + 45), "page 200, cut out", font=fs, fill=INK)
    arrow(d, x + 110, t.bottom + 62, x + 60, t.bottom + 6, width=2)
    d.text((t.right + 80, y - 60), "page 67", font=fs, fill=INK)
    crossed(d, x, 540, [("[", 0), ("2", 1), (", 755, 128]", 0)], mono(36))
    rx = 840
    arrow(d, t.right + 100, y + 90, rx - 70, y + 90)
    t2 = tmatrix(d, rx, y, VR, VC, CELL, M=P[0], cw=104)
    d.text((rx - 40, 540), "[755, 128]", font=mono(36), fill=INK)
    d.text((rx - 40, y - 90), "2 axes left", font=fs, fill=INK)
    d.text((40, 75), "axis 0 is answered with page 200, so axis 0 leaves the shape", font=fs, fill=A0)
    img.save(out)


def index_cases(out: Path, cases) -> None:
    """Index expressions on pages: what each one picks, highlighted, and the result's shape."""
    rows_n = (len(cases) + 1) // 2
    img, d = canvas(20 + rows_n * 600)
    fs = font(30)
    hls = []
    for i, (expr, shape, picks) in enumerate(cases):
        ox, oy = 30 + (i % 2) * 650, 30 + (i // 2) * 600
        d.text((ox, oy), expr, font=mono(32), fill=INK)
        ts = []
        for p in range(2):
            x = ox + 60 + p * 300
            text_c(d, x + 106, oy + 70, f"page {NUMBERS[p]}", font(26))
            ts.append(tmatrix(d, x, oy + 140, IR, VC, PAGE_LIGHT[p], cw=56, ch=32, dots_h=34))
        for p, r0, r1, c0, c1 in picks:
            hls.append(span(ts[p], r0, r1, c0, c1))
        d.text((ox, oy + 535), "result shape", font=fs, fill=INK)
        d.text((ox + 200, oy + 535), shape, font=mono(30), fill=INK)
    # Each expression heads its own panel, and its highlight is the panel's one mark: no arrow is needed.
    highlight(img, hls)
    img.save(out)


# ---- Changing the shape ----

def reshape(out: Path) -> None:
    """The 744 visual tokens' vectors of page 200, reshaped to the page's grid of 31 rows of 24."""
    img, d = canvas(760)
    fs = font(30)
    band = lambda i: CELL if (i // 24) % 2 == 0 else LIGHT_BLUE
    d.text((40, 20), "visual: [744, 128]", font=mono(30), fill=INK)
    rows = [0, 1, None, 23, 24, None, 47, None, 153, None, 743]
    t = tmatrix(d, 120, 120, rows, [0], lambda r, c: band(r), cw=200, ch=36, dots_h=34, col_labels=False)
    d.text((120, t.bottom + 15), "one row: a vector", font=font(26), fill=INK)
    d.text((120, t.bottom + 50), "of 128 elements", font=font(26), fill=INK)
    gx, gy, s = 640, 140, 16
    d.text((560, 20), "visual.reshape(31, 24, 128)", font=mono(30), fill=INK)
    d.text((560, 60), "[31, 24, 128]", font=mono(30), fill=INK)
    for rr in range(31):
        for cc in range(24):
            d.rectangle([gx + cc * s, gy + rr * s, gx + cc * s + s, gy + rr * s + s], fill=band(rr * 24),
                        outline=(250, 250, 250))
    d.rectangle([gx, gy, gx + 24 * s, gy + 31 * s], outline=INK, width=3)
    for rr in (0, 30):
        d.text((gx - 100, gy + rr * s - 8), f"row {rr}", font=font(26), fill=GRAY)
    text_c(d, gx + s / 2, gy - 22, "0", font(26), fill=GRAY)
    text_c(d, gx + 23.5 * s, gy - 22, "23", font(26), fill=GRAY)
    arrow(d, 360, 300, gx - 110, 300)
    box = (gx + 9 * s, gy + 6 * s, gx + 10 * s, gy + 7 * s)
    d = highlight(img, [span(t, 153, 153, 0, 0), (box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3)])
    d.text((gx + 24 * s + 40, gy + 30), "grid[6, 9]:", font=fs, fill=INK)
    d.text((gx + 24 * s + 40, gy + 70), "row 153", font=fs, fill=INK)
    d.text((gx + 24 * s + 40, gy + 110), "of visual", font=fs, fill=INK)
    arrow(d, gx + 24 * s + 35, gy + 50, box[2] + 6, (box[1] + box[3]) / 2, width=2)
    d.text((40, 680), "the same 744 vectors, in the same order: rows 0 to 23 become grid row 0", font=fs, fill=INK)
    img.save(out)


def reshape_rule(out: Path) -> None:
    """Which shapes the 744 x 128 elements can take, and -1 computed from the other sizes."""
    img, d = canvas(520)
    mf = mono(30)
    rows = [("visual.reshape(31, 24, 128)", "31 × 24 × 128 = 95,232", "allowed", A1),
            ("visual.reshape(31, 25, 128)", "31 × 25 × 128 = 99,200", "error: 95,232 elements needed", RED),
            ("visual.reshape(31, -1, 128)", "-1 = 95,232 ÷ (31 × 128) = 24", "shape [31, 24, 128]", A1)]
    d.text((40, 20), "visual: 744 × 128 = 95,232 elements", font=font(36), fill=INK)
    for k, (expr, calc, verdict, col) in enumerate(rows):
        y = 100 + k * 135
        d.text((40, y), expr, font=mf, fill=INK)
        d.text((80, y + 50), calc, font=mf, fill=INK)
        d.text((720, y + 50), verdict, font=font(30), fill=col)
    img.save(out)


def view_copy(out: Path) -> None:
    """A view shares the original's elements in memory; a copy has its own."""
    img, d = canvas(520)
    f, fs = font(34), font(30)
    d.text((40, 20), "a view: one block of memory, two tensors", font=f, fill=INK)
    d.text((40, 80), "memory", font=fs, fill=INK)
    d.rectangle([40, 130, 640, 180], fill=LIGHT_BLUE, outline=INK, width=2)
    d.text((720, 75), "visual: [744, 128]", font=mono(30), fill=INK)
    d.text((720, 205), "grid: [31, 24, 128]", font=mono(30), fill=INK)
    arrow(d, 710, 95, 600, 130)
    arrow(d, 710, 225, 600, 180)
    d.text((40, 290), "a copy: its own block of memory", font=f, fill=INK)
    d.rectangle([40, 360, 640, 410], fill=LIGHT_BLUE, outline=INK, width=2)
    d.rectangle([40, 440, 640, 490], fill=LIGHT_ORANGE, outline=INK, width=2)
    d.text((720, 365), "original", font=fs, fill=INK)
    d.text((720, 445), "copy", font=fs, fill=INK)
    img.save(out)


# ---- Arithmetic and broadcasting ----

ER = [0, None, 157, None, 754]
EC = [0, None, 127]


def elementwise(out: Path) -> None:
    """pages[0] + pages[1], position by position."""
    P = real().pages
    img, d = canvas(470)
    fs = font(30)
    y = 130
    S = P[0] + P[1]
    xs = [90, 500, 910]
    heads = ["pages[0]", "pages[1]", "result"]
    ts = []
    for k, (x, h, M, col) in enumerate(zip(xs, heads, [P[0], P[1], S], [CELL, TEXT_TOK, PAD])):
        d.text((x, 30), h, font=mono(30), fill=INK)
        ts.append(tmatrix(d, x, y, ER, EC, col, M=M, row_labels=k == 0))
    for x, op in ((xs[0] + 252, "+"), (xs[1] + 252, "=")):
        text_c(d, x + 79, y + 102, op, font(56))
    d = highlight(img, [t.boxes[(157, 0)] for t in ts])
    d.text((40, 380), f"at [157, 0]: {P[0, 157, 0]:.4f} + {P[1, 157, 0]:.4f} = {S[157, 0]:.4f}, each rounded to 4 decimal places", font=fs,
           fill=INK)
    img.save(out)


def scalar_mul(out: Path) -> None:
    """pages[0] * 2: the scalar applied to every element."""
    P = real().pages
    img, d = canvas(470)
    fs = font(30)
    y = 130
    d.text((90, 30), "pages[0] * 2", font=mono(30), fill=INK)
    t1 = tmatrix(d, 90, y, ER, EC, CELL, M=P[0])
    text_c(d, t1.right + 50, y + 110, "×", font(56))
    d.rectangle([t1.right + 100, y + 90, t1.right + 160, y + 132], fill=PAD, outline=INK, width=2)
    text_c(d, t1.right + 130, y + 111, "2", font(26))
    text_c(d, t1.right + 210, y + 110, "=", font(56))
    t2 = tmatrix(d, t1.right + 260, y, ER, EC, PAD, M=P[0] * 2, row_labels=False)
    d = highlight(img, [t1.boxes[(157, 0)], t2.boxes[(157, 0)]])
    d.text((40, 380), f"at [157, 0]: {P[0, 157, 0]:.4f} × 2 = {P[0, 157, 0] * 2:.4f}, each rounded to 4 decimal places", font=fs, fill=INK)
    img.save(out)


def broadcast_rule(out: Path) -> None:
    """The broadcasting rule: sizes compared from the last axis."""
    img, d = canvas(600)
    f, fs = font(34), font(30)
    mf = mono(34)
    d.text((40, 20), "sizes lined up from the last axis", font=f, fill=INK)
    cols = [700, 830, 960]
    cases = [(["", "755", "128"], ["", "755", "1"], ["", "755", "128"], "128 and 1: one is 1", A1),
             (["2", "755", "128"], ["", "755", "128"], ["2", "755", "128"], "one tensor has no axis", A1),
             (["", "755", "128"], ["", "744", "128"], None, "755 and 744: error", RED)]
    for k, (a, b, r, why, col) in enumerate(cases):
        y = 100 + k * 165
        for j in range(3):
            text_c(d, cols[j], y + 20, a[j] or "-", mf)
            text_c(d, cols[j], y + 65, b[j] or "-", mf)
        d.line([(cols[0] - 50, y + 95), (cols[2] + 50, y + 95)], fill=INK, width=2)
        if r:
            for j in range(3):
                if r[j]:
                    text_c(d, cols[j], y + 115, r[j], mono(34), fill=col)
        d.text((40, y + 40), why, font=fs, fill=col)
        d.text((cols[2] + 90, y + 95), "result" if r else "", font=fs, fill=INK)
    img.save(out)


NR = [0, 1, 2, None, 754]


def norm_fig(out: Path) -> None:
    """raw[0].norm(dim=1, keepdim=True): the norm of each of page 200's vectors, kept as a [755, 1] column."""
    Rw, N = raw(), raw_norms()
    img, d = canvas(470)
    fs = font(30)
    d.text((40, 20), "raw[0].norm(dim=1, keepdim=True)", font=mono(32), fill=INK)
    y = 120
    t = tmatrix(d, 100, y, NR, VC, CELL, M=Rw[0])
    arrow(d, t.right + 30, y + 100, t.right + 150, y + 100)
    t2 = tmatrix(d, t.right + 200, y, NR, [0], PAD, M=N[0][:, None], col_labels=False, row_labels=False)
    d.text((100, t.bottom + 30), "raw[0]: [755, 128]", font=mono(28), fill=INK)
    d.text((t.right + 200, t.bottom + 30), "[755, 1]", font=mono(28), fill=INK)
    d.text((t2.right + 40, y + 20), "each row's norm:", font=fs, fill=INK)
    d.text((t2.right + 40, y + 60), "the square root of", font=fs, fill=INK)
    d.text((t2.right + 40, y + 100), "the sum of its 128", font=fs, fill=INK)
    d.text((t2.right + 40, y + 140), "elements squared", font=fs, fill=INK)
    img.save(out)


def broadcasting(out: Path) -> None:
    """raw[0] / lengths: a [755, 1] column used across a [755, 128] matrix, each row divided by its own norm."""
    Rw, N, P = raw(), raw_norms(), real().pages
    img, d = canvas(640)
    fs = font(30)
    y = 160
    d.text((40, 20), "raw[0] / lengths", font=mono(34), fill=INK)
    d.text((90, 85), "raw[0]: [755, 128]", font=fs, fill=INK)
    t1 = tmatrix(d, 90, y, NR, EC, CELL, M=Rw[0])
    text_c(d, t1.right + 35, y + 100, "÷", font(56))
    xl = t1.right + 70
    d.text((xl, 85), "lengths: [755, 1]", font=fs, fill=INK)
    L = np.repeat(N[0][:, None], 128, axis=1)
    t2 = tmatrix(d, xl, y, NR, EC, lambda r, c: PAD if c == 0 else GHOST, M=L, row_labels=False)
    text_c(d, t2.right + 35, y + 100, "=", font(56))
    xr = t2.right + 70
    d.text((xr, 85), "result: [755, 128]", font=fs, fill=INK)
    tmatrix(d, xr, y, NR, EC, G, M=P[0], row_labels=False)
    d.text((xl, t2.bottom + 25), "the column, used as if repeated", font=fs, fill=INK)
    d.text((xl, t2.bottom + 60), "128 times (no copy is made)", font=fs, fill=INK)
    ry = 500
    d.text((40, ry), "sizes compared from the last axis:", font=fs, fill=INK)
    for k, (ax, a, b2, rr) in enumerate([(1, "128", "1", "128 (one of them is 1)"), (0, "755", "755", "755 (equal)")]):
        d.text((40, ry + 50 + k * 45), f"axis {ax}:  {a} and {b2}  ->  {rr}", font=mono(30), fill=INK)
    img.save(out)


def block_broadcast(out: Path) -> None:
    """raw.norm(dim=2, keepdim=True): the [2, 755, 1] slice of norms used along axis 2, to [2, 755, 128]."""
    N = raw_norms()
    img, d = canvas(660)
    fs = font(30)
    d.text((40, 20), "lengths = raw.norm(dim=2, keepdim=True)", font=mono(32), fill=INK)
    y = 270
    t = block_front(d, 140, y, NR, [0], M=N[0][:, None], back=PAD, front=PAD, row_labels=True)
    d.text((80, y - 160), "the norms:", font=fs, fill=INK)
    d.text((80, y - 120), "1 per vector", font=fs, fill=INK)
    d.text((100, t.bottom + 30), "[2, 755, 1]", font=mono(32), fill=INK)
    tx = 560
    arrow(d, t.right + 110, y + 100, tx - 70, y + 100)
    L = np.repeat(N[0][:, None], 128, axis=1)
    t2 = block_front(d, tx, y, NR, EC, M=L, back=PAD, front=PAD, row_labels=True,
                     color=lambda r, c: PAD if c == 0 else GHOST)
    double_arrow(d, tx + 10, t2.bottom + 25, t2.right - 10, t2.bottom + 25, A2)
    d.text((tx, t2.bottom + 45), "used along axis 2: 1 -> 128", font=fs, fill=A2)
    d.text((tx, t2.bottom + 90), "[2, 755, 128], no copy made", font=mono(30), fill=INK)
    d.text((40, 610), "raw / lengths: each vector of raw divided by its own norm", font=fs, fill=INK)
    img.save(out)


# ---- Matrix multiplication ----

BEST = 394          # page 200's vector that query[3], the token relay, matches best


def dot(out: Path) -> None:
    """The dot product of query[3] and pages[0, 394]: the products position by position, summed."""
    r = real()
    q, v = r.query[3], r.pages[0, BEST]
    img, d = canvas(470)
    fs = font(30)
    d.text((40, 20), f"query[3] @ pages[0, {BEST}]", font=mono(32), fill=INK)
    cols = [0, 1, 2, None, 127]
    x = 420
    tmatrix(d, x, 130, [0], cols, TXT, M=[q], row_labels=False)
    tmatrix(d, x, 172, [0], cols, CELL, M=[v], row_labels=False, col_labels=False)
    tmatrix(d, x, 240, [0], cols, PAD, M=[q * v], row_labels=False, col_labels=False)
    d.text((40, 135), "query[3], relay", font=fs, fill=INK)
    d.text((40, 177), f"pages[0, {BEST}]", font=fs, fill=INK)
    d.text((40, 245), "products", font=fs, fill=INK)
    d.text((40, 340), f"sum of the 128 products: {float(q @ v):.4f}", font=font(34), fill=INK)
    img.save(out)


def matmul_shapes(out: Path) -> None:
    """[24, 128] @ [128, 755] -> [24, 755]: inner sizes equal; entry [3, 394] is row 3 times column 394."""
    img, d = canvas(500)
    fs = font(30)
    A = (80, 120, 330, 220)
    Bx = (450, 100, 560, 360)
    C = (690, 120, 1090, 220)
    for box, col, lab in [(A, TXT, "[24, 128]"), (Bx, CELL, "[128, 755]"), (C, PAD, "[24, 755]")]:
        d.rectangle(box, fill=col, outline=INK, width=3)
        text_c(d, (box[0] + box[2]) / 2, box[1] - 30, lab, mono(30))
    text_c(d, 390, 170, "@", font(48))
    text_c(d, 625, 170, "=", font(48))
    ry = A[1] + 30
    cx = Bx[0] + 70
    d = highlight(img, [(A[0], ry, A[2], ry + 12), (cx, Bx[1], cx + 12, Bx[3]), (C[0] + 230, ry, C[0] + 242, ry + 12)])
    d.text((A[0], A[3] + 20), "row 3", font=font(26), fill=INK)
    arrow(d, A[0] + 40, A[3] + 18, A[0] + 60, ry + 14, width=2)
    d.text((Bx[2] + 10, Bx[3] - 40), f"column {BEST}", font=font(26), fill=INK)
    arrow(d, Bx[2] + 8, Bx[3] - 25, cx + 14, Bx[3] - 40, width=2)
    d.text((C[0] + 160, C[3] + 20), f"entry [3, {BEST}]", font=font(26), fill=INK)
    arrow(d, C[0] + 236, C[3] + 18, C[0] + 236, ry + 14, width=2)
    d.text((40, 395), "inner sizes: 128 and 128, equal; result: the outer sizes, [24, 755]", font=fs, fill=INK)
    d.text((40, 440), f"entry [3, {BEST}] = row 3 of the first · column {BEST} of the second", font=fs, fill=INK)
    img.save(out)


def transpose_fig(out: Path) -> None:
    """pages[0].T: page 200's rows become columns."""
    img, d = canvas(560)
    fs = font(30)
    d.text((40, 20), "pages[0].T: [755, 128] -> [128, 755]", font=mono(32), fill=INK)
    rows = [0, 1, None, 157, None, 754]
    t = tmatrix(d, 110, 120, rows, VC, LIGHT_BLUE, cw=56, ch=34, dots_h=34)
    arrow(d, t.right + 40, 220, t.right + 140, 220)
    t2 = tmatrix(d, t.right + 220, 120, VC, rows, LIGHT_BLUE, cw=56, ch=34, dots_h=34)
    d = highlight(img, [span(t, 157, 157, 0, 127), span(t2, 0, 127, 157, 157)])
    y = max(t.bottom, t2.bottom) + 30
    d.text((40, y), "page 200's vector 157, a row before, is column 157 after", font=fs, fill=INK)
    img.crop((0, 0, W, y + 60)).save(out)


MC = [0, None, BEST, None, 754]


def matmul(out: Path) -> None:
    """query @ pages[0].T: every query vector times every page vector, one dot product per entry of the result."""
    S = sims200()
    img, d = canvas(620)
    f, fs = font(32), font(30)
    y = 200
    d.text((40, 20), "query @ pages[0].T", font=mono(34), fill=INK)
    d.text((80, 90), "query", font=f, fill=INK)
    d.text((80, 130), "[24, 128]", font=mono(28), fill=INK)
    tq = tmatrix(d, 80, y, QR, VC, TXT, cw=50, ch=40)
    text_c(d, tq.right + 35, y + 90, "@", font(44))
    ax = tq.right + 110
    d.text((ax, 90), "pages[0].T", font=f, fill=INK)
    d.text((ax, 130), "[128, 755]", font=mono(28), fill=INK)
    tp = tmatrix(d, ax, y, VR[:2] + [None, 127], MC, LIGHT_BLUE, cw=60, ch=40)
    text_c(d, tp.right + 35, y + 90, "=", font(44))
    rx = tp.right + 110
    d.text((rx, 90), "result", font=f, fill=INK)
    d.text((rx, 130), "[24, 755]", font=mono(28), fill=INK)
    tr = tmatrix(d, rx, y, QR, MC, PAD, M=S)
    d = highlight(img, [span(tq, 3, 3, 0, 127), span(tp, 0, 127, BEST, BEST), tr.boxes[(3, BEST)]])
    d.text((40, 500), f"row 3, column {BEST}: query[3] · pages[0, {BEST}] = {S[3, BEST]:.4f}", font=fs, fill=INK)
    d.text((40, 545), "[24, 128] @ [128, 755] -> [24, 755]: the inner sizes (128) must be equal", font=fs, fill=INK)
    img.save(out)


# ---- The maximum and the sum along an axis ----

def block_max(out: Path) -> None:
    """pages.max(dim=1): the block squashed flat along axis 1, keeping each element's highest over 755 positions."""
    P = real().pages
    M = P.max(axis=1)
    img, d = canvas(620)
    fs = font(30)
    d.text((40, 20), "pages.max(dim=1)", font=mono(34), fill=INK)
    x, y = 100, 230
    t = block_front(d, x, y, VR, VC, M=P[0])
    for c in VC:
        if c is not None:
            cx = (t.cx[c][0] + t.cx[c][1]) / 2 + 70
            arrow(d, cx, y - 60 - 75, cx, y - 60 - 10)
    double_arrow(d, x - 70, y + 10, x - 70, t.bottom - 10, A1)
    d.text((x, t.bottom + 30), "[2, 755, 128]", font=mono(32), fill=INK)
    d.text((x, t.bottom + 75), "axis 1 (which position?) is squashed", font=fs, fill=A1)
    rx = 760
    arrow(d, t.right + 100, y + 80, rx - 80, y + 80)
    tm = tmatrix(d, rx, y, [0, 1], VC, lambda r, c: PAGE_COLOR[r], M=M, row_labels=False)
    for k, n in enumerate(NUMBERS):
        d.text((rx + 4 + tm.right - rx + 10, tm.ry[k][0] + 6), f"page {n}", font=font(26), fill=INK)
    d.text((rx, tm.bottom + 30), "[2, 128]", font=mono(32), fill=INK)
    d.text((rx, tm.bottom + 75), "each element's highest", font=fs, fill=INK)
    d.text((rx, tm.bottom + 110), "over the 755 positions", font=fs, fill=INK)
    img.save(out)


def max_cols():
    S = sims200()
    best = S.argmax(axis=1)
    keep = sorted({int(best[r]) for r in QR if r is not None})
    cols = []
    for c in keep:
        cols += [None, c] if cols or c > 0 else [c]
    return S, best, cols + [None]


def max_only(out: Path) -> None:
    """sims.max(dim=1): the highest value in each row, and its column."""
    S, best, cols = max_cols()
    img, d = canvas(560)
    fs = font(30)
    d.text((40, 20), "sims.max(dim=1)", font=mono(34), fill=INK)
    y = 140
    t = tmatrix(d, 90, y, QR, cols, PAD, M=S, cw=100, ch=42)
    d.text((90, t.bottom + 20), "sims: [24, 755]", font=mono(28), fill=INK)
    arrow(d, t.right + 15, y + 110, t.right + 70, y + 110)
    vx = t.right + 85
    tv = tmatrix(d, vx, y, QR, [0], PAD, M=S.max(axis=1)[:, None], cw=100, ch=42, row_labels=False,
                 col_labels=False)
    ix = tv.right + 30
    for r_ in QR:
        if r_ is not None:
            y0, y1 = tv.ry[r_]
            d.rectangle([ix, y0, ix + 70, y1], fill=PAD, outline=INK, width=2)
            text_c(d, ix + 35, (y0 + y1) / 2, str(best[r_]), font(26))
    vdots(d, ix + 35, tv.ry[3][1] + 20)
    d.text((vx, t.bottom + 20), "values", font=mono(26), fill=INK)
    d.text((ix - 10, t.bottom + 20), "indices", font=mono(26), fill=INK)
    d.text((vx, t.bottom + 55), "[24]", font=mono(26), fill=INK)
    d.text((ix, t.bottom + 55), "[24]", font=mono(26), fill=INK)
    boxes = [t.boxes[(r_, int(best[r_]))] for r_ in QR if r_ is not None]
    d = highlight(img, boxes)
    img.save(out)


def sum_only(out: Path) -> None:
    """sum() with no axis: the 24 highest values added, one scalar: page 200's MaxSim."""
    S = sims200()
    v = S.max(axis=1)
    img, d = canvas(460)
    y = 100
    d.text((40, 20), "best.values.sum()", font=mono(34), fill=INK)
    t = tmatrix(d, 90, y, QR, [0], PAD, M=v[:, None], col_labels=False)
    d.text((90, t.bottom + 20), "[24]", font=mono(30), fill=INK)
    arrow(d, t.right + 30, y + 130, t.right + 420, y + 130)
    d.text((t.right + 40, y + 70), f"{v[0]:.4f} + {v[1]:.4f} + … + {v[23]:.4f}", font=font(30), fill=INK)
    sx = t.right + 440
    d.rectangle([sx, y + 105, sx + 130, y + 155], fill=G, outline=INK, width=2)
    text_c(d, sx + 65, y + 130, f"{v.sum():.4f}", font(28))
    d.text((sx + 35, y + 175), "[ ]", font=mono(30), fill=INK)
    img.save(out)


def matmul_cos(out: Path) -> None:
    """query[3] and pages[0, 394], both unit vectors: their dot product is the cosine of the angle between them."""
    r = real()
    c = float(r.query[3] @ r.pages[0, BEST])
    ang = float(np.degrees(np.arccos(c)))
    img, d = canvas(520)
    fs = font(30)
    d.text((40, 20), f"query[3] and pages[0, {BEST}], both of norm 1", font=font(32), fill=INK)
    ax, ay, L = 120, 330, 280
    arrow(d, ax, ay, ax + L, ay, width=4)
    a = np.radians(ang)
    arrow(d, ax, ay, ax + L * np.cos(a), ay - L * np.sin(a), width=4)
    d.text((ax + L + 10, ay - 15), "query[3]", font=fs, fill=INK)
    d.text((ax + L * np.cos(a) + 10, ay - L * np.sin(a) - 30), f"pages[0, {BEST}]", font=fs, fill=INK)
    d.arc([ax - 70, ay - 70, ax + 70, ay + 70], -ang, 0, fill=RED, width=3)
    d.text((ax + 80, ay - 60), f"{ang:.2f}°", font=fs, fill=RED)
    tx = 680
    d.text((tx, 150), f"dot product: {c:.4f}", font=fs, fill=INK)
    d.text((tx, 200), f"= cos {ang:.2f}°", font=fs, fill=INK)
    d.text((tx, 250), "their cosine similarity", font=fs, fill=INK)
    d.text((40, 420), "each vector has 128 elements; they are drawn in the flat plane the two of them span,",
           font=font(28), fill=INK)
    d.text((40, 460), "where the angle between them is the same", font=font(28), fill=INK)
    img.save(out)


def real_score(out: Path) -> None:
    """The question's 24 vectors against page 200's 755: the [24, 755] matrix, its row maxima and their sum."""
    sims = sims200()
    img, d = canvas(1070)
    f, fs = font(34), font(30)
    d.text((40, 20), "query @ pages[0].T: [24, 128] @ [128, 755] -> [24, 755]", font=f, fill=INK)
    x0, y0, rh, hw = 40, 130, 36, 700
    lo, hi = sims.min(), sims.max()
    t = (sims - lo) / (hi - lo)
    heat = np.stack([255 - 200 * t, 255 - 120 * t, np.full_like(t, 255)], axis=-1)
    heat = np.clip(heat, 0, 255).astype(np.uint8)
    hm = Image.fromarray(heat).resize((hw, 24 * rh), Image.NEAREST)
    img.paste(hm, (x0, y0))
    d.rectangle([x0, y0, x0 + hw, y0 + 24 * rh], outline=INK, width=2)
    best = sims.argmax(axis=1)
    marks = [(x0 + c * hw / 755 - 10, y0 + r * rh + 4, x0 + c * hw / 755 + 10, y0 + r * rh + rh - 4)
             for r, c in enumerate(best)]
    d = highlight(img, marks)
    for m in marks:
        d.rectangle(m, outline=INK, width=2)
    d.text((x0, y0 - 50), "755 page vectors across; 24 query vectors down", font=fs, fill=INK)
    text_c(d, x0 + hw / 2, y0 + 24 * rh + 35, "yellow: each row's highest value; darker: higher", fs)
    mx = x0 + hw + 70
    arrow(d, x0 + hw + 8, y0 + 12 * rh, mx - 8, y0 + 12 * rh)
    d.text((mx, y0 - 50), ".max(dim=1)", font=mono(28), fill=INK)
    vals = sims.max(axis=1)
    for r, v in enumerate(vals):
        d.rectangle([mx, y0 + r * rh, mx + 150, y0 + r * rh + rh], fill=PAD, outline=INK, width=1)
        text_c(d, mx + 75, y0 + r * rh + rh / 2, f"{v:.4f}", mono(28))
    d.text((mx + 40, y0 + 24 * rh + 15), "[24]", font=mono(30), fill=INK)
    mid = y0 + 12 * rh
    arrow(d, mx + 165, mid, mx + 320, mid)
    d.text((mx + 175, mid - 55), ".sum()", font=mono(28), fill=INK)
    d.text((mx + 170, mid + 20), f"{vals.sum():.4f}", font=font(40), fill=INK)
    d.text((mx + 200, mid + 75), "[ ]", font=mono(30), fill=INK)
    img.save(out)


def transpose12(out: Path) -> None:
    """pages.transpose(1, 2): in each page, the page vectors become columns."""
    img, d = canvas(520)
    fs = font(30)
    d.text((40, 20), "pages.transpose(1, 2): [2, 755, 128] -> [2, 128, 755]", font=mono(30), fill=INK)
    rows = [0, 1, None, 157, None, 754]
    # page 67 behind page 200, down and to the right, so the column labels stay clear of it
    t = block_front(d, 110, 130, rows, VC, color=LIGHT_BLUE, cw=56, ch=34, front=LIGHT_BLUE, back=LIGHT_ORANGE,
                    col_labels=True, step=(50, 40))
    arrow(d, t.right + 110, 260, t.right + 210, 260)
    t2 = block_front(d, t.right + 290, 130, VC, rows, color=LIGHT_BLUE, cw=56, ch=34, front=LIGHT_BLUE,
                     back=LIGHT_ORANGE, col_labels=True, step=(50, 40))
    d = highlight(img, [span(t, 157, 157, 0, 127), span(t2, 0, 127, 157, 157)])
    d.text((40, 460), "in each page, vector 157, a row before, is column 157 after", font=fs, fill=INK)
    img.save(out)


def block_bmm(out: Path) -> None:
    """query @ pages.transpose(1, 2): the query meets every page's matrix at once: [2, 24, 755]."""
    img, d = canvas(700)
    fs = font(30)
    d.text((40, 20), "query @ pages.transpose(1, 2)", font=mono(34), fill=INK)
    d.text((40, 75), "[24, 128] @ [2, 128, 755] -> [2, 24, 755]", font=mono(30), fill=INK)
    y = 260
    d.rectangle([40, y, 240, y + 80], fill=TXT, outline=INK, width=3)
    d.text((40, y + 100), "query", font=fs, fill=INK)
    d.text((40, y + 140), "[24, 128]", font=mono(28), fill=INK)
    text_c(d, 290, y + 40, "@", font(48))
    bx = 350
    slab(d, bx, y - 20, 140, 240, 2, (60, -60), [CELL, TEXT_TOK])
    d.rectangle([bx, y - 20, bx + 140, y + 220], fill=CELL, outline=INK, width=3)
    d.text((bx, y + 240), "[2, 128, 755]", font=mono(28), fill=INK)
    d.text((bx + 210, y - 60), "page 67", font=font(26), fill=INK)
    text_c(d, bx + 70, y + 100, "page 200", font(26))
    text_c(d, 640, y + 40, "=", font(48))
    rx = 720
    slab(d, rx, y, 380, 80, 2, (60, -60), [PAD, LIGHT_ORANGE])
    d.rectangle([rx, y, rx + 380, y + 80], fill=LIGHT_BLUE, outline=INK, width=3)
    text_c(d, rx + 190, y + 40, "page 200: [24, 755]", font(26))
    d.text((rx + 450, y - 30), "page 67", font=font(26), fill=INK)
    d.text((rx, y + 100), "[2, 24, 755]", font=mono(28), fill=INK)
    d.text((40, 590), "axis 0: which page?  axis 1: which query vector?  axis 2: which page vector?",
           font=font(29), fill=INK)
    d.text((40, 635), "each entry: the dot product of one query vector and one page vector", font=fs, fill=INK)
    img.save(out)


def block_score(out: Path) -> None:
    """max(dim=2) squashes the page-vector axis, sum(dim=1) the query axis: one score per page."""
    r = real()
    S = np.einsum("qe,pke->pqk", r.query, r.pages)
    M = S.max(axis=2)
    sums = M.sum(axis=1)
    img, d = canvas(600)
    fs = font(30)
    heads = [(40, "all_sims", "[2, 24, 755]"), (530, ".max(dim=2).values", "[2, 24]"), (930, ".sum(dim=1)", "[2]")]
    for x, h, shp in heads:
        d.text((x, 30), h, font=mono(30), fill=INK)
        d.text((x, 75), shp, font=mono(30), fill=INK)
    y = 230
    slab(d, 40, y, 330, 200, 2, (50, -50), [LIGHT_BLUE, LIGHT_ORANGE])
    d.rectangle([40, y, 370, y + 200], fill=LIGHT_BLUE, outline=INK, width=3)
    text_c(d, 205, y + 100, "page 200: [24, 755]", font(26))
    arrow(d, 440, y + 100, 515, y + 100)
    t = block_front(d, 580, y, QR, [0], M=M[0][:, None], front=PAD, back=LIGHT_ORANGE, step=(50, -50))
    arrow(d, t.right + 70, y + 100, 915, y + 100)
    for k, (n, col) in enumerate([(200, PAD), (67, LIGHT_ORANGE)]):
        yy = y + 60 + k * 80
        d.rectangle([940, yy, 1080, yy + 50], fill=col, outline=INK, width=2)
        text_c(d, 1010, yy + 25, f"{sums[k]:.4f}", font(28))
        d.text((1100, yy + 10), f"page {n}", font=font(26), fill=INK)
    d.text((40, 530), f"one score per page: {sums[0]:.4f} for page 200, {sums[1]:.4f} for page 67", font=font(32),
           fill=INK)
    img.save(out)


def to_device(out: Path) -> None:
    """A tensor moved between devices: .to("mps") and .cpu()."""
    img, d = canvas(370)
    fs = font(30)
    for x, name, label in [(40, "cpu", "the CPU"), (760, "mps", "the Mac's GPU")]:
        d.rounded_rectangle([x, 40, x + 500, 330], radius=18, outline=INK, width=3)
        d.text((x + 20, 55), f'device "{name}": {label}', font=fs, fill=INK)
    for x in (120, 840):
        d.rectangle([x, 150, x + 300, 230], fill=CELL, outline=INK, width=2)
        text_c(d, x + 150, 190, "[755, 128]", mono(28))
    arrow(d, 560, 170, 740, 170)
    d.text((575, 115), '.to("mps")', font=mono(26), fill=INK)
    arrow(d, 740, 240, 560, 240)
    d.text((585, 255), ".cpu()", font=mono(26), fill=INK)
    img.save(out)


def maxsim_mini(out: Path) -> None:
    """MaxSim at a glance: four of the question's tokens, each with its best-matching visual token on page 200, and
    the 24 best matches adding up to the page's score."""
    r, S = real(), sims200()
    k = 0.55
    s = 28 * k
    W2 = 1240
    img = Image.new("RGB", (W2, 590), "white")
    px, py = 440, 50
    pg = page200().resize((int(672 * k), int(868 * k)))
    picks = [11, 6, 3, 10]                      # engine, manual, relay, descent: top to bottom on the page
    boxes = []
    for i in picks:
        v = int(S[i].argmax()) - r.first
        rr, cc = divmod(v, r.cols)
        boxes.append((cc * s, rr * s, cc * s + s, rr * s + s))
    highlight(pg, [(int(a) - 3, int(b) - 3, int(c) + 3, int(d_) + 3) for a, b, c, d_ in boxes])
    img.paste(pg, (px, py))
    d = ImageDraw.Draw(img)
    d.rectangle([px, py, px + pg.width, py + pg.height], outline=INK, width=2)
    text_c(d, px + pg.width / 2, py + pg.height + 25, "page 200", font(30))
    f = font(36)
    for n, (i, b) in enumerate(zip(picks, boxes)):
        y = 90 + n * 100
        word = r.tokens[i].strip()
        d.text((40, y - 20), f"\u201c{word}\u201d", font=f, fill=INK)
        d.text((235, y - 20), f"{S[i].max():.2f}", font=f, fill=INK)
        arrow(d, 330, y, px + b[0] - 6, py + (b[1] + b[3]) / 2)
    d.text((40, 10), "question token, best match", font=font(28), fill=GRAY)
    total = S.max(1).sum()
    note(d, 860, 150, ["the best matches", "of all 24 question", "tokens, added up:"], f=font(34), step=46)
    d.text((860, 300), f"{total:.2f}", font=font(64), fill=INK)
    d.text((860, 385), "page 200\u2019s score", font=font(34), fill=INK)
    img.save(out)


# The round trip, for the chapter's opening: ingestion, then a question to the answer. The last three read
# out/answer_p200_zoom.png, which ask.py writes on the run in runs/ch10-ask-k7.txt.
ZOOM = ROOT / "out/answer_p200_zoom.png"
PROG = (235, 242, 255)
GPU = (225, 245, 230)
DB = (255, 240, 225)


def box(d, b, fill, title, f=None, outline=INK, w=3, tpos="top"):
    d.rounded_rectangle(b, 16, fill=fill, outline=outline, width=w)
    f = f or font(28)
    if tpos == "top":
        d.text((b[0] + 18, b[1] + 12), title, font=f, fill=INK)
    else:
        text_c(d, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, title, f)


def row(d, y, items, f):
    xs = []
    x = 60
    for lab, col, w in items:
        box(d, [x, y, x + w, y + 80], col, lab, f=f, tpos="mid")
        xs.append((x, x + w))
        x += w + 45
    for (a0, a1_), (b0, b1) in zip(xs, xs[1:]):
        arrow(d, a1_ + 6, y + 40, b0 - 6, y + 40)
    return xs


def chip(d, cx, cy, text):
    """A Qdrant call, drawn on the edge of Qdrant's box."""
    f = mono(22)
    w = d.textlength(text, font=f) + 24
    d.rectangle([cx - w / 2, cy - 20, cx + w / 2, cy + 20], fill=(255, 255, 255), outline=INK, width=2)
    text_c(d, cx, cy, text, f)
    return cx - w / 2, cy - 20, cx + w / 2, cy + 20


def thumb(n, w=110):
    from PIL import Image
    im = Image.open(PAGE_DIR / f"n{n:03d}.jpg").convert("RGB")
    return im.resize((w, int(im.height * w / im.width)))


TERM = (30, 30, 34)
TTXT = (230, 230, 230)
TGRN = (140, 220, 140)


def terminal(d, b, lines, f=None, step=None):
    f = f or mono(20)
    step = step or int(f.size * 1.45)
    d.rounded_rectangle(b, 14, fill=TERM)
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse([b[0] + 18 + i * 30, b[1] + 16, b[0] + 36 + i * 30, b[1] + 34], fill=c)
    for i, (t, col) in enumerate(lines):
        d.text((b[0] + 24, b[1] + 56 + i * step), t, font=f, fill=col)


def title(d, t, y=30):
    s = 32
    while d.textlength(t, font=font(s)) > 1200:
        s -= 1
    d.text((60, y), t, font=font(s), fill=INK)


def stack(d, sx, sy, lines, w=250, h=80):
    for k in (2, 1, 0):
        d.rounded_rectangle([sx + k * 12, sy - k * 12, sx + w + k * 12, sy + h - k * 12], 14,
                            fill=CELL, outline=INK, width=2)
    n = len(lines)
    for i, t in enumerate(lines):
        text_c(d, sx + w / 2, sy + h / 2 + (i - (n - 1) / 2) * 30, t, font(26 if i == 0 else 19))


STORED = ["point", "page tensor + payload"]


def point_fig(out: Path) -> None:
    """What one point in pages holds: page 200's id, vectors and payload, read from Qdrant."""
    from qdrant_client import QdrantClient
    import os
    p = QdrantClient(os.environ.get("QDRANT_URL", "http://localhost:6333")).retrieve(
        "pages", [200], with_vectors=True)[0]
    pl, vec = p.payload, p.vector
    img, d = canvas(815)
    title(d, "One point in pages: page 200 as stored in Qdrant")
    box(d, [60, 90, 1240, 785], DB, f"point {p.id}", f=font(28))
    f, m, note = font(24), mono(22), font(20)
    # id
    d.text((100, 150), "id", font=f, fill=INK)
    d.text((300, 150), str(p.id), font=m, fill=INK)
    d.text((620, 152), "the page index", font=note, fill=GRAY)
    # vectors
    d.text((100, 215), "vectors", font=f, fill=INK)
    r, c = len(vec["cells"]), len(vec["cells"][0])
    d.rounded_rectangle([300, 205, 580, 255], 8, fill=CELL, outline=INK, width=2)
    text_c(d, 440, 230, f"page tensor [{r} x {c}]", font(21))
    d.text((620, 218), "compared with the query's tensor", font=note, fill=GRAY)
    # payload
    d.text((100, 275), "payload", font=f, fill=INK)
    rows = [
        ("page", pl["page"], ""),
        ("image_key", f"'{pl['image_key']}'", "where the page image is stored"),
        ("kind", f"'{pl['kind']}'", ""),
        ("document", f"'{pl['document']}'", ""),
        ("section", f"'{pl['section']}'", ""),
        ("grid", str(pl["grid"]), "rows x columns of visual tokens\n(28 x 28 pixels, one vector each)"),
        ("first_cell", pl["first_cell"], "where the visual tokens' vectors start"),
        ("model", f"'{pl['model']}'", "the model that made the vectors"),
    ]
    y0, step = 285, 58
    for i, (k, v, n) in enumerate(rows):
        y = y0 + i * step
        d.text((300, y), f"{k}:", font=m, fill=INK)
        d.text((500, y), str(v), font=m, fill=INK)
    d = highlight(img, [(292, y0 + 5 * step - 6, 1220, y0 + 6 * step + 34)])
    for i, (k, v, n) in enumerate(rows):
        if n:
            y = y0 + i * step
            tw = d.textlength(str(v), font=m)
            d.multiline_text((max(500 + tw + 30, 880), y + 2), n, font=note, fill=GRAY, spacing=5)
    arrow(d, 260, 745, 292, y0 + 6 * step - 10)
    d.text((100, 755), "grid and first_cell let ask.py find which part of the page each visual token covers, to highlight the answer",
           font=font(19), fill=RED)
    img.save(out)


def flow_ingest_user(out: Path) -> None:
    img, d = canvas(720)
    title(d, "1. Ingestion: the user runs ingest.py; it stores each page's tensor in Qdrant")
    box(d, [60, 90, 1240, 330], (255, 255, 255), "corpus/apollo-lm/pages/", f=mono(28))
    x = 110
    for n in (138, 184, 200, 201, 597):
        t = thumb(n, 110)
        img.paste(t, (x, 140))
        text_c(d, x + 55, 302, f"n{n:03d}.jpg", font(24))
        x += 230
    arrow(d, 650, 336, 650, 384)
    f = mono(30)
    terminal(d, [60, 390, 1240, 690], [("$ uv run ingest.py", TGRN),
                                       ("model vidore/colqwen2-v1.0-hf on mps, loaded in 2.7 s", TTXT),
                                       ("  pages 1-4 of 42  (10 s)", TTXT), ("  pages 5-8 of 42  (20 s)", TTXT),
                                       ("  ...", TTXT)], f=f)
    img.save(out)



def badge(d, cx, cy, n):
    """A step number, matching the numbered list under the figure."""
    d.ellipse([cx - 20, cy - 20, cx + 20, cy + 20], fill=INK)
    text_c(d, cx, cy, str(n), font(24), fill=(255, 255, 255))


def flow_ingest(out: Path) -> None:
    img, d = canvas(640)
    title(d, "2. Ingestion: ingest.py embeds each page and upserts it into Qdrant")
    f = font(24)
    xs = row(d, 110, [("page 200", (255, 255, 255), 165), ("processor", PROG, 150), ("ColQwen2", GPU, 150),
                      ("page 200's tensor: 755 vectors", CELL, 360)], f)
    text_c(d, (xs[2][0] + xs[2][1]) / 2, 220, "on the Mac's GPU", font(22))
    for n, x in ((1, xs[1][0]), (2, xs[2][0])):
        badge(d, x, 110, n)
    qx0, qy0, qx1, qy1 = 520, 300, 1260, 600
    box(d, [qx0, qy0, qx1, qy1], DB, "Qdrant", f=font(26))
    vx = (xs[3][0] + xs[3][1]) / 2
    c = chip(d, vx, qy0, "upsert")
    badge(d, c[0], c[1], 3)
    arrow(d, vx, 196, vx, c[1] - 4)
    stack(d, 960, 445, STORED, w=250, h=90)
    d.line([(vx, c[3] + 4), (vx, 490)], fill=INK, width=3)
    arrow(d, vx, 490, 954, 490)
    img.save(out)


def flow_ask_user(out: Path) -> None:
    img, d = canvas(330)
    title(d, "3. Asking: the user asks a question")
    terminal(d, [60, 100, 1240, 290], [("$ uv run ask.py \"Which relay handles a manual", TGRN),
                                       ("  start of the descent engine?\"", TGRN)], f=mono(30))
    img.save(out)



def flow_retrieve(out: Path) -> None:
    img, d = canvas(800)
    title(d, "4. Retrieval: the search tool runs for each query string Claude writes")
    d.text((60, 90), "Claude writes, from the question:  search(query='descent engine manual start relay')",
           font=mono(20), fill=INK)
    f = font(24)
    xs = row(d, 140, [("the query string", (255, 255, 255), 200), ("processor", PROG, 150), ("ColQwen2", GPU, 150),
                      ("the query string's tensor: 18 vectors", SPECIAL, 410)], f)
    text_c(d, (xs[2][0] + xs[2][1]) / 2, 250, "on the Mac's GPU", font(22))
    for n, x in ((1, xs[0][0]), (2, xs[1][0])):
        badge(d, x, 140, n)
    qx0, qy0, qx1, qy1 = 520, 330, 1260, 760
    box(d, [qx0, qy0, qx1, qy1], DB, "Qdrant", f=font(26))
    vx = (xs[3][0] + xs[3][1]) / 2
    c = chip(d, vx, qy0, "query_points")
    badge(d, c[0], c[1], 3)
    arrow(d, vx, 226, vx, c[1] - 4)
    cb = [vx - 120, 460, vx + 40, 540]
    box(d, cb, (255, 255, 255), "MaxSim", f=f, tpos="mid")
    arrow(d, vx - 40, c[3] + 4, vx - 40, cb[1] - 6)
    stack(d, 980, 455, STORED, w=240, h=90)
    arrow(d, 974, 500, cb[2] + 6, 500)
    arrow(d, vx - 40, cb[3] + 6, vx - 40, 650)
    d.line([(vx - 40, 650), (460, 650)], fill=INK, width=3)
    arrow(d, 460, 650, 425, 650)
    box(d, [60, 540, 420, 760], (255, 250, 200), "the 3 best pages, best first", f=font(22))
    for i, t in enumerate(["page 597: 13.07", "page 200: 12.82", "page 184: 12.56"]):
        d.text((90, 590 + i * 40), t, font=font(24), fill=INK)
    img.save(out)


def flow_pages(out: Path) -> None:
    img, d = canvas(660)
    title(d, "5. The search tool returns the 3 best page images to Claude")
    f = font(24)
    box(d, [60, 110, 330, 290], (255, 250, 200), "the 3 best", f=font(22))
    for i, n in enumerate([597, 200, 184]):
        d.text((90, 150 + i * 40), f"page {n}", font=f, fill=INK)
    box(d, [390, 110, 820, 290], (255, 255, 255), "their object keys, from their payloads", f=font(22))
    for i, n in enumerate([597, 200, 184]):
        d.text((415, 150 + i * 40), f"pages/n{n:03d}.jpg", font=mono(22), fill=INK)
    arrow(d, 336, 200, 384, 200)
    box(d, [880, 110, 1240, 290], DB, "file storage", f=font(24))
    text_c(d, 1060, 200, "the page images", font(22))
    arrow(d, 826, 200, 874, 200)
    arrow(d, 1060, 296, 1060, 360)
    box(d, [560, 360, 1240, 620], (255, 255, 255), "the tool result", f=font(22))
    x = 590
    for n in (597, 200, 184):
        t = thumb(n, 120)
        d.text((x, 400), f"Page {n}:", font=font(20), fill=INK)
        img.paste(t, (x + 90, 400))
        x += 215
    box(d, [60, 400, 440, 580], GPU, "Claude Sonnet 5.5", f=font(24))
    for i, t in enumerate(["reads the page images,", "then searches again", "or answers"]):
        d.text((84, 450 + i * 36), t, font=font(22), fill=INK)
    arrow(d, 554, 490, 446, 490)
    img.save(out)


def agent_loop(out: Path) -> None:
    """The agent loop in ask.py, as a sequence diagram of the run in runs/ch10-ask-k7.txt."""
    run = (ROOT / "runs/ch10-ask-k7.txt").read_text()
    import re
    queries = re.findall(r"search\(query='([^']+)'\)", run)
    hits = [re.findall(r"page (\d+)", l) for l in run.splitlines() if l.strip().startswith("page ") and "(" in l]
    img, d = canvas(1150)
    title(d, "The agent loop: ask.py calls Claude, runs the tool calls Claude asks for, and sends back the results")
    X = {"claude": 170, "ask": 740, "tool": 1120}
    heads = [("claude", "Claude Sonnet 5.5", GPU, 250), ("ask", "ask.py, the agent", PROG, 250),
             ("tool", "search tool", (255, 255, 255), 230)]
    for k, lab, col, w in heads:
        box(d, [X[k] - w / 2, 90, X[k] + w / 2, 160], col, lab, f=font(24), tpos="mid")
        for y in range(200 if k == "tool" else 166, 1120, 16):
            d.line([(X[k], y), (X[k], y + 8)], fill=GRAY, width=2)
    text_c(d, X["tool"], 182, "see 4. Retrieval", font(19), fill=GRAY)
    m, f, small = mono(19), font(21), font(18)

    def msg(a, b, y, lines, reply=False):
        """A call: solid line, filled head. A reply: dashed line, open head."""
        x1 = X[b] + (12 if X[b] < X[a] else -12)
        if reply:
            step = 1 if x1 > X[a] else -1
            for x in range(X[a], x1, 18 * step):
                d.line([(x, y), (x + 10 * step if abs(x + 10 * step - X[a]) < abs(x1 - X[a]) else x1, y)],
                       fill=INK, width=3)
            d.line([(x1 - 18 * step, y - 10), (x1, y), (x1 - 18 * step, y + 10)], fill=INK, width=3)
        else:
            arrow(d, X[a], y, x1, y)
        x0 = min(X[a], X[b]) + 24
        for i, (t, fo) in enumerate(lines):
            d.text((x0, y - 12 - (len(lines) - i) * 27), t, font=fo, fill=INK)

    msg("ask", "claude", 290, [("model call 1: the question", f), ("+ the definitions of both tools:", f),
                               ("search and read_page", m)])
    # the loop frame
    d.rectangle([40, 330, 1260, 990], outline=INK, width=2)
    guard = "loop [the reply has tool_use blocks]"
    d.rectangle([40, 330, 64 + d.textlength(guard, font=font(20)), 366], fill=(245, 245, 245), outline=INK, width=2)
    d.text((52, 336), guard, font=font(20), fill=INK)
    msg("claude", "ask", 550, [("reply 1: 2 tool_use blocks", f), ("search", m), (f"query='{queries[0]}'", m),
                               ("search", m), (f"query='{queries[1]}'", m)], reply=True)
    msg("ask", "tool", 630, [("each query string, in turn", f)])
    msg("tool", "ask", 740, [("the 3 best pages,", f), ("for each query", f)], reply=True)
    d.text((X["tool"] - 240, 750), "pages " + ", ".join(hits[0]), font=small, fill=GRAY)
    d.text((X["tool"] - 240, 776), "pages " + ", ".join(hits[1]), font=small, fill=GRAY)
    msg("ask", "claude", 940, [("model call 2: 2 tool_result blocks,", f), ("3 page images in each:", f),
                               (f"pages {', '.join(hits[0])} and {', '.join(hits[1])}", f),
                               ("(page 200 is sent twice)", f)])
    msg("claude", "ask", 1080, [("reply 2: text, the answer citing [p200]", f), ("no tool_use, so the loop ends", f)],
        reply=True)
    # the start: room above ask.py for where the sequence begins
    OFF = 120
    full, fd = canvas(img.height + OFF)
    full.paste(img.crop((0, 0, W, 80)), (0, 0))
    full.paste(img.crop((0, 80, W, img.height)), (0, 80 + OFF))
    cx, cy = X["ask"], 118
    fd.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=INK)
    arrow(fd, cx, cy + 16, cx, 90 + OFF - 6)
    fd.text((cx + 30, cy - 30), "start: the user runs", font=font(21), fill=INK)
    fd.text((cx + 30, cy - 2), 'uv run ask.py "Which relay ... ?"', font=mono(19), fill=INK)
    full.save(out)


def flow_answer(out: Path) -> None:
    from PIL import Image
    S = 220                                   # the prompt box above Claude's answer
    img, d = canvas(740 + S)
    title(d, "6. Checking the answer, then highlighting it on the page")
    f = font(22)
    hl = (255, 236, 110)
    box(d, [60, 95, 1240, 95 + 190], (255, 255, 255), "From ask.py's system prompt", f=font(24))
    fm = mono(20)
    plines = ["... Answer only from what you can see on the pages, and end each sentence",
              "with the page it came from, like [p200]. Then add one last line, 'Look for: '",
              "followed by the words printed on the page where the answer is shown, exactly",
              "as printed, including the part's label or number if it has one."]
    start = plines[1].index("Then")
    for i, t in enumerate(plines):
        y = 145 + i * 32
        x = 85
        if i == 1:
            x0 = x + d.textlength(t[:start], font=fm)
            d.rectangle([x0 - 3, y - 3, x + d.textlength(t, font=fm) + 3, y + 26], fill=hl)
        elif i >= 2:
            d.rectangle([x - 3, y - 3, x + d.textlength(t, font=fm) + 3, y + 26], fill=hl)
        d.text((x, y), t, font=fm, fill=INK)
    box(d, [60, 100 + S, 760, 320 + S], GPU, "Claude's answer", f=font(24))
    for i, t in enumerate(["The manual start of the descent engine is", "handled by relay K7. ... [p200]", "",
                           "Look for: K7 MANUAL DES ENG START"]):
        y = 148 + S + i * 38
        if t.startswith("Look for"):
            d.rectangle([80, y - 4, 85 + d.textlength(t, font=f) + 6, y + 30], fill=hl)
        d.text((85, y), t, font=f, fill=INK)
    lf = 148 + S + 3 * 38 + 13
    ax = 1000
    d.line([(ax, 95 + 190 + 4), (ax, lf)], fill=INK, width=3)
    arrow(d, ax, lf, 85 + d.textlength("Look for: K7 MANUAL DES ENG START", font=f) + 14, lf)
    arrow(d, 410, 326 + S, 410, 374 + S)
    box(d, [60, 380 + S, 760, 480 + S], (255, 255, 255), "", f=f)
    text_c(d, 410, 412 + S, "ask.py checks: every sentence cites a page index", f)
    text_c(d, 410, 446 + S, "this run's tool calls returned", f)
    arrow(d, 410, 486 + S, 410, 534 + S)
    box(d, [60, 540 + S, 760, 650 + S], (255, 255, 255), "", f=f)
    for i, t in enumerate(["ask.py highlights the answer on page 200:", "the words after Look for:"]):
        text_c(d, 410, 576 + S + i * 38, t, f)
    z = Image.open(ZOOM).convert("RGB").resize((330, 330))
    img.paste(z, (880, 360 + S))
    d.rectangle([880, 360 + S, 1210, 690 + S], outline=INK, width=2)
    arrow(d, 766, 595 + S, 874, 595 + S)
    img.save(out)


def flow_user_out(out: Path) -> None:
    import textwrap
    from PIL import Image
    raw = open(ROOT / "runs/ch10-ask-k7.txt").read().splitlines()[4:14]
    lines = []
    for t in raw:
        ind = len(t) - len(t.lstrip())
        col = TGRN if t.startswith("The manual") else TTXT
        if not t.strip():
            lines.append(("", TTXT)); continue
        for w in textwrap.wrap(t.strip(), 62 - ind):
            lines.append((" " * ind + w, col))
    f = mono(28)
    step = int(f.size * 1.4)
    th = 80 + len(lines) * step
    img, d = canvas(100 + th + 30 + 420)
    title(d, "7. Back to the user: the answer, and page 200 with the answer highlighted")
    terminal(d, [60, 90, 1240, 90 + th], lines, f=f, step=step)
    y = 90 + th + 30
    z = Image.open(ZOOM).convert("RGB").resize((400, 400))
    img.paste(z, (60, y))
    d.rectangle([60, y, 460, y + 400], outline=INK, width=2)
    for i, t in enumerate(["out/answer_p200_zoom.png, which ask.py opens:", "page 200, zoomed in on the highlighted answer"]):
        d.text((500, y + 160 + i * 44), t, font=font(30), fill=INK)
    img.save(out)


# ---- The opening card: the whole book on one page ----

def card_vectors(out: Path) -> None:
    """A visual token of page 200 and a token of the question, each turned into a vector of 128 numbers."""
    r = real()
    W2 = 1240
    img = Image.new("RGB", (W2, 670), "white")
    d = ImageDraw.Draw(img)
    k = 0.42
    s = 28 * k
    px, py = 40, 60
    pg = page200().resize((int(672 * k), int(868 * k)))
    x0, y0 = 9 * 28, 6 * 28                                  # K7's visual token: row 6, column 9
    bx = (9 * s, 6 * s, 10 * s, 7 * s)
    highlight(pg, [(int(bx[0]) - 2, int(bx[1]) - 2, int(bx[2]) + 2, int(bx[3]) + 2)])
    img.paste(pg, (px, py))
    d.rectangle([px, py, px + pg.width, py + pg.height], outline=INK, width=2)
    text_c(d, px + pg.width / 2, py + pg.height + 22, "page 200", font(26))
    # The visual token, enlarged, its 4 image patches marked.
    z = 6
    tx, ty = 400, 70
    img.paste(page200().crop((x0, y0, x0 + 28, y0 + 28)).resize((28 * z, 28 * z), Image.NEAREST), (tx, ty))
    d.line([(tx + 14 * z, ty), (tx + 14 * z, ty + 28 * z)], fill=BLUE, width=3)
    d.line([(tx, ty + 14 * z), (tx + 28 * z, ty + 14 * z)], fill=BLUE, width=3)
    d.rectangle([tx, ty, tx + 28 * z, ty + 28 * z], outline=RED, width=4)
    d.line([(px + bx[2], py + bx[1]), (tx, ty)], fill=RED, width=1)
    d.line([(px + bx[2], py + bx[3]), (tx, ty + 28 * z)], fill=RED, width=1)
    note(d, tx - 10, ty + 28 * z + 12, ["one visual token:", "4 image patches,", "28 \u00d7 28 pixels"], f=font(24), step=30)
    f = mono(24)
    def vec(y, v):
        t = f"[{v[0]:.3f}, {v[1]:.3f}, {v[2]:.3f}, \u2026, {v[127]:.3f}]"
        d.text((700, y), t, font=f, fill=INK)
        d.text((700, y + 40), "a vector of 128 numbers", font=font(24), fill=GRAY)
    arrow(d, tx + 28 * z + 20, ty + 14 * z, 690, ty + 14 * z)
    vec(ty + 14 * z - 16, r.pages[0, r.k7])
    # A token of the question.
    qy = 580
    d.text((40, qy - 85), "the question: \u201cWhich relay handles a manual start of the descent engine?\u201d",
           font=font(26), fill=INK)
    i = [n for n, t in enumerate(r.tokens) if t.strip() == "relay"][0]
    w = d.textlength("\u201crelay\u201d", font=font(30)) + 30
    d.rounded_rectangle([400, qy - 25, 400 + w, qy + 25], 10, fill=LIGHT_ORANGE, outline=INK, width=2)
    text_c(d, 400 + w / 2, qy, "\u201crelay\u201d", font(30))
    d.text((400, qy + 35), "one token of the question", font=font(24), fill=GRAY)
    arrow(d, 400 + w + 20, qy, 690, qy)
    vec(qy - 16, r.query[i])
    img.save(out)


def card_agent(out: Path) -> None:
    """The agent: the language model writes a query, the search tool returns page images, the model answers."""
    W2 = 1240
    img = Image.new("RGB", (W2, 330), "white")
    d = ImageDraw.Draw(img)
    f = font(26)
    box(d, [30, 110, 230, 210], (255, 255, 255), "the question", f=f, tpos="mid")
    box(d, [330, 90, 590, 230], GPU, "language model", f=font(28), tpos="mid")
    box(d, [930, 90, 1210, 230], PROG, "search tool", f=font(28), tpos="mid")
    arrow(d, 236, 160, 324, 160)
    arrow(d, 596, 120, 924, 120)
    text_c(d, 760, 95, "1. a query", f)
    arrow(d, 924, 200, 596, 200)
    text_c(d, 760, 228, "2. the best page images", f)
    arrow(d, 460, 236, 460, 280)
    text_c(d, 475, 305, "3. the answer, from the page images: \u2026 relay K7. [p200]", f)
    img.save(out)


def card_check(out: Path) -> None:
    """The check: the page the answer names was returned by the search tool; then the answer highlighted on it."""
    from PIL import Image as I
    W2 = 1240
    img = I.new("RGB", (W2, 420), "white")
    d = ImageDraw.Draw(img)
    f = font(26)
    box(d, [30, 40, 600, 190], GPU, "the answer", f=font(26))
    d.text((50, 88), "\u2026 handled by relay K7. [p200]", font=f, fill=INK)
    d.text((50, 130), "Look for: K7 MANUAL DES ENG START", font=f, fill=INK)
    box(d, [30, 240, 600, 380], (255, 255, 255), "code checks", f=font(26))
    d.text((50, 288), "[p200]: was page 200 returned by", font=f, fill=INK)
    d.text((50, 326), "the search tool?  yes, passed", font=f, fill=INK)
    arrow(d, 315, 196, 315, 234)
    z = I.open(ZOOM).convert("RGB").resize((340, 340))
    img.paste(z, (860, 40))
    d.rectangle([860, 40, 1200, 380], outline=INK, width=2)
    arrow(d, 606, 310, 850, 250)
    text_c(d, 1030, 402, "page 200, the answer in a red box", font(24))
    img.save(out)



def card_sizes(out: Path) -> None:
    """RAG over text: one vector of 1,024 numbers per chunk; here: 755 vectors of 128 numbers per page, to scale."""
    W2 = 1240
    img = Image.new("RGB", (W2, 590), "white")
    d = ImageDraw.Draw(img)
    f = font(26)
    u = 800 / 1024                                    # pixels per number
    bx = 380
    # RAG over text.
    d.text((40, 20), "RAG over text", font=font(28), fill=INK)
    d.rounded_rectangle([40, 65, 300, 145], 8, fill=(255, 255, 255), outline=INK, width=2)
    for i in range(4):
        d.line([(55, 82 + i * 16), (285 - (40 if i == 3 else 0), 82 + i * 16)], fill=GRAY, width=3)
    d.text((40, 152), "one chunk of text", font=font(22), fill=GRAY)
    arrow(d, 310, 105, bx - 12, 105)
    d.rectangle([bx, 92, bx + 1024 * u, 118], fill=TEXT_TOK, outline=INK, width=2)
    d.text((bx, 128), "1 vector of 1,024 numbers", font=f, fill=INK)
    # Multimodal search: page 200 cut into its 31 x 24 visual tokens, each with a vector of its own.
    d.text((40, 200), "multimodal search", font=font(28), fill=INK)
    k = 0.34
    c = 28 * k
    px, py = 40, 245
    pg = page200().resize((int(672 * k), int(868 * k)))
    picks = [(3, 21), (6, 9), (20, 4)]                # three visual tokens, K7's in the middle
    highlight(pg, [(int(cc * c), int(rr * c), int(cc * c + c), int(rr * c + c)) for rr, cc in picks])
    img.paste(pg, (px, py))
    for i in range(25):
        d.line([(px + i * c, py), (px + i * c, py + 31 * c)], fill=(235, 120, 120), width=1)
    for i in range(32):
        d.line([(px, py + i * c), (px + 24 * c, py + i * c)], fill=(235, 120, 120), width=1)
    d.rectangle([px, py, px + pg.width, py + pg.height], outline=INK, width=2)
    d.text((px, py + pg.height + 6), "page 200: 31 rows \u00d7 24 visual tokens", font=font(22), fill=INK)
    for rr, cc in picks:
        d.rectangle([px + cc * c, py + rr * c, px + cc * c + c, py + rr * c + c], outline=RED, width=3)
    by = 250
    for i, (rr, cc) in enumerate(picks):
        y = py + rr * c + c / 2 - 10
        d.rectangle([bx, y, bx + 128 * u, y + 20], fill=CELL, outline=INK, width=2)
        d.line([(px + cc * c + c / 2, py + rr * c + c / 2), (bx - 4, y + 10)], fill=INK, width=2)
        d.ellipse([px + cc * c + c / 2 - 3, py + rr * c + c / 2 - 3, px + cc * c + c / 2 + 3, py + rr * c + c / 2 + 3], fill=INK)
    for y in (py + 9.5 * c, py + 15 * c):
        vdots(d, bx + 64 * u, y)
    vdots(d, bx + 64 * u, py + 23.5 * c)
    d.rectangle([bx, py + 26 * c, bx + 128 * u, py + 26 * c + 20], fill=CELL, outline=INK, width=2)
    note(d, bx + 128 * u + 30, by, ["each visual token gets its own vector", "of 128 numbers: 744 visual tokens,",
                                    "plus 11 tokens the model adds,", "755 vectors, 96,640 numbers for one page"],
         f=f, step=36)
    img.save(out)


FIGURES = [
    # the round trip
    ("flow-ingest-user", flow_ingest_user), ("flow-ingest", flow_ingest), ("flow-ask-user", flow_ask_user),
    ("flow-retrieve", flow_retrieve), ("flow-pages", flow_pages), ("agent-loop", agent_loop), ("flow-answer", flow_answer), ("card-vectors", card_vectors), ("card-agent", card_agent),
    ("card-check", card_check), ("card-sizes", card_sizes),
    ("flow-user-out", flow_user_out), ("maxsim-mini", maxsim_mini), ("point", point_fig),
    # the opening: from page 200 and the question to the tensors
    ("read", read_fig), ("patches", patches_fig), ("merge", merge_fig), ("visual-tokens", visual_tokens_fig),
    ("order", order_fig), ("prompt", prompt_fig), ("prompt-lines", prompt_lines_fig), ("prompt-ids", prompt_ids_fig),
    ("positions", positions_fig), ("vector", vector_fig), ("matrix", matrix_fig), ("pages", pages_fig),
    ("question-tokens", question_tokens_fig), ("query", query_fig),
    # what a tensor is, and its shape
    ("dims", dims), ("shape", shape_fig), ("scalar-shape", scalar_shape), ("numel", numel),
    ("block-axes", block_axes), ("batch-axis", batch_axis), ("axis-ops", axis_ops),
    ("loop-vs-matmul", loop_vs_matmul), ("batching", batching), ("storage", storage),
    # indexing, shape, arithmetic, broadcasting
    ("block-index", block_index),
    ("index-int", lambda o: index_cases(o, [
        ("pages[0]", "[755, 128]", [(0, 0, 754, 0, 127)]),
        ("pages[0, 157]", "[128]", [(0, 157, 157, 0, 127)]),
        ("pages[0, 157, 0]", f"[ ]   (the scalar {real().pages[0, 157, 0]:.4f})", [(0, 157, 157, 0, 0)])])),
    ("index-colon", lambda o: index_cases(o, [
        ("pages[:, 157]", "[2, 128]", [(0, 157, 157, 0, 127), (1, 157, 157, 0, 127)])])),
    ("index-slice", lambda o: index_cases(o, [("pages[0, 4:748]", "[744, 128]", [(0, 4, 747, 0, 127)])])),
    ("reshape", reshape), ("reshape-rule", reshape_rule), ("view", view_copy),
    ("elementwise", elementwise), ("scalar-mul", scalar_mul), ("broadcast-rule", broadcast_rule),
    ("norm", norm_fig), ("broadcasting", broadcasting), ("block-broadcast", block_broadcast),
    # matrix multiplication, the maximum and the sum, MaxSim
    ("dot", dot), ("matmul-shapes", matmul_shapes), ("transpose", transpose_fig), ("matmul", matmul),
    ("block-max", block_max), ("max", max_only), ("sum", sum_only), ("matmul-cos", matmul_cos),
    ("real-score", real_score), ("transpose12", transpose12), ("block-bmm", block_bmm), ("block-score", block_score),
    # the model's input, data type and device
    ("frames", frames), ("real-batch", real_batch), ("pixel-row", pixel_row),
    ("dtypes", dtypes), ("memory", memory), ("to-device", to_device), ("same-device", same_device),
]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    names = sys.argv[2:]
    for name, fn in FIGURES:
        if not names or name in names:
            fn(out / f"ch00t-{name}.png")
