"""Draw the figures for Appendix D, How ColQwen2 Learned to Match Questions and Pages. The figures with numbers use the
book's model and data: four questions from the handbook and their four pages, read from Qdrant's collection `pages`,
and the question "Which relay handles a manual start of the descent engine?" against page 200. The figures of the
training itself draw what the ColPali paper (Faysse et al., ICLR 2025) describes, with no numbers of their own.

With the pages ingested into a Qdrant server (README, "Using a Qdrant server"):

QDRANT_URL=http://localhost:6333 uv run appendix_figures.py <out-dir> [names...]
"""

import math
import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from tensor_figures import (CELL, GRAY, INK, LIGHT_BLUE, PAD, RED, SPECIAL, TEXT_TOK, W, arrow, canvas, embedder,
                            font, highlight, mono, note, page200, page_image, real, sims200, text_c, thumb)

# Four questions, each answered by a different page of the handbook.
BATCH = [("Which relay handles a manual start of the descent engine?", 200),
         ("How many positions can the alignment optical telescope be set to?", 67),
         ("What color is the tracking light on the lunar module?", 715),
         ("What pushes the water out of the descent stage water tank?", 511)]
LIGHT_PURPLE = (240, 235, 250)
MODEL = (225, 245, 230)          # the model's parts, as in the round-trip figures
FROZEN = (235, 235, 235)
GREEN = (40, 130, 60)


@cache
def batch():
    """The four pages' vectors as Qdrant stores them, the four questions' vectors from the model, and M, the 4 x 4
    matrix of MaxSim scores: M[i, j] is question i against page j."""
    from mmsearch import store
    client = store.open_db()
    ns = [n for _, n in BATCH]
    pts = {p.id: p for p in client.retrieve(store.COLLECTION, ids=ns, with_vectors=["cells"])}
    pages = [np.array(pts[n].vector["cells"], dtype=np.float32) for n in ns]
    e = embedder()
    queries = [e.embed_query(q)[0].astype(np.float32) for q, _ in BATCH]
    M = np.array([[float((q @ p.T).max(1).sum()) for p in pages] for q in queries])
    return SimpleNamespace(pages=pages, queries=queries, M=M, ns=ns)


def wrap(d, text, f, width):
    """Split text into lines no wider than width pixels."""
    lines, cur = [], ""
    for w in text.split():
        t = f"{cur} {w}".strip()
        if d.textlength(t, font=f) > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = t
    return lines + [cur]


def grid_lines(d, x, y, w, h, color=RED):
    """Page 200's visual-token boundaries, every 28 of the model's 672 x 868 pixels, over a page drawn w x h."""
    for c in range(0, 673, 28):
        d.line([(x + c * w / 672, y), (x + c * w / 672, y + h)], fill=color, width=1)
    for r in range(0, 869, 28):
        d.line([(x, y + r * h / 868), (x + w, y + r * h / 868)], fill=color, width=1)


def sym(d, x, y, parts, f):
    """Text with s+ and s- written as s with a raised sign, readable at print size: parts are strings, and the
    tokens "s+" and "s-" in them become the symbols. Returns the end x."""
    fs = f
    for part in parts:
        if part in ("s+", "s-"):
            d.text((x, y), "s", font=f, fill=INK)
            x += d.textlength("s", font=f) + 1
            sign = "+" if part == "s+" else "\u2212"
            d.text((x, y - f.size * 0.3), sign, font=fs, fill=INK)
            x += d.textlength(sign, font=fs) + 2
        else:
            d.text((x, y), part, font=f, fill=INK)
            x += d.textlength(part, font=f)
    return x


def boxed(d, b, fill, lines, f, outline=INK, width=3):
    d.rounded_rectangle(b, 16, fill=fill, outline=outline, width=width)
    n = len(lines)
    for i, t in enumerate(lines):
        text_c(d, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2 + (i - (n - 1) / 2) * (f.size + 8), t, f)


def chip_row(d, x, y, tokens, f, maxx, rowh=60, fill=LIGHT_PURPLE):
    x0 = x
    for t in tokens:
        w = d.textlength(t, font=f) + 18
        if x + w > maxx:
            x, y = x0, y + rowh
        d.rectangle([x, y, x + w, y + 44], fill=fill, outline=INK, width=2)
        d.text((x + 9, y + 8), t, font=f, fill=INK)
        x += w + 8
    return y + 44


def vec_rows(d, x, y, n, color, w=260, h=26, gap=6):
    """n vectors drawn as bars of one color, one per row. Returns the bottom edge."""
    for k in range(n):
        d.rectangle([x, y + k * (h + gap), x + w, y + k * (h + gap) + h], fill=color, outline=INK, width=2)
    return y + n * (h + gap)


# ---- 1. The question and the page, as tokens ----

def tokens_fig(out: Path) -> None:
    """The question as its 24 tokens and page 200 as its 744 visual tokens."""
    r = real()
    img, d = canvas(620)
    pw, ph = 330, int(330 * 868 / 672)
    px, py = 60, 120
    img.paste(page200().resize((pw, ph)), (px, py))
    grid_lines(d, px, py, pw, ph)
    d.rectangle([px, py, px + pw, py + ph], outline=INK, width=2)
    d.text((px, 40), "page 200: 744 visual tokens", font=font(30), fill=INK)
    d.text((470, 40), "the question: 24 tokens", font=font(30), fill=INK)
    bottom = chip_row(d, 470, 120, r.tokens, mono(26), W - 40)
    note(d, 470, bottom + 50, ["Both inputs reach the model as a", "sequence of tokens."], f=font(30))
    img.save(out)


# ---- 2. One model, two kinds of token, one 128-value output layer ----

def model_diagram(d, img, trained=False):
    """The model: the page through the vision encoder, the question's tokens directly, both through the language
    model, then the projection layer to 128 values. With trained=True, the trained parts are highlighted and the
    gradients drawn flowing back from the loss."""
    f = font(28)
    t = page200().resize((110, int(110 * 868 / 672)))
    img.paste(t, (60, 100))
    d.rectangle([60, 100, 170, 100 + t.height], outline=INK, width=2)
    text_c(d, 115, 100 + t.height + 25, "page", font(26))
    venc = [220, 120, 420, 230]
    boxed(d, venc, FROZEN if trained else MODEL, ["vision", "encoder"], f)
    arrow(d, 176, 175, venc[0] - 6, 175)
    d.rectangle([60, 400, 170, 444], fill=LIGHT_PURPLE, outline=INK, width=2)
    text_c(d, 115, 422, "question", font(26))
    lm = [470, 100, 790, 500]
    d.rounded_rectangle(lm, 16, fill=MODEL, outline=INK, width=3)
    text_c(d, (lm[0] + lm[2]) / 2, 135, "language model", f)
    layers = []
    for k in range(5):
        y = 175 + k * 62
        d.rectangle([485, y, 705, y + 44], fill=(255, 255, 255), outline=INK, width=2)
        text_c(d, 595, y + 22, "transformer layer", font(26))
        layers.append((485, y, 705, y + 44))
    arrow(d, venc[2] + 6, 175, lm[0] - 6, 175)
    arrow(d, 176, 422, lm[0] - 6, 422)
    proj = [830, 220, 990, 380]
    boxed(d, proj, (255, 255, 255), ["projection", "layer"], f)
    arrow(d, lm[2] + 6, 300, proj[0] - 6, 300)
    vx = 1040
    d.text((vx, 95), "128 values each", font=font(26), fill=INK)
    yb = vec_rows(d, vx, 140, 4, CELL, w=200)
    yq = vec_rows(d, vx, yb + 24, 3, SPECIAL, w=200)
    arrow(d, proj[2] + 6, 300, vx - 8, 300)
    return SimpleNamespace(venc=venc, lm=lm, layers=layers, proj=proj, vx=vx, yb=yb, yq=yq)


def model_fig(out: Path) -> None:
    """One model reads both kinds of token, and one projection layer maps every output to 128 values."""
    img, d = canvas(720)
    m = model_diagram(d, img)
    d = highlight(img, [m.proj])
    text_c(d, (m.proj[0] + m.proj[2]) / 2, (m.proj[1] + m.proj[3]) / 2 - 18, "projection", font(28))
    text_c(d, (m.proj[0] + m.proj[2]) / 2, (m.proj[1] + m.proj[3]) / 2 + 18, "layer", font(28))
    note(d, 640, 560, ["a new layer, added for retrieval;", "starts from random values"], f=font(28), step=40)
    arrow(d, 900, 555, 905, m.proj[3] + 8)
    legend_sq(d, m.vx, m.yq + 24)
    img.save(out)


def legend_sq(d, x, y):
    for k, (col, lab) in enumerate([(CELL, "visual tokens"), (SPECIAL, "question tokens")]):
        d.rectangle([x, y + k * 45, x + 34, y + k * 45 + 30], fill=col, outline=INK, width=2)
        d.text((x + 46, y + k * 45), lab, font=font(26), fill=INK)


# ---- 3. The training pairs ----

TRAIN = [("DocVQA", 39463, CELL), ("InfoVQA", 10074, LIGHT_BLUE), ("TAT-DQA", 13251, CELL),
         ("arXivQA", 10000, LIGHT_BLUE), ("web-crawled PDFs", 45940, TEXT_TOK)]


def pairs_fig(out: Path) -> None:
    """The ColPali paper's 118,695 question-page pairs, by source (Table 3)."""
    img, d = canvas(640)
    f = font(28)
    d.text((60, 30), "one pair:", font=f, fill=INK)
    d.rectangle([220, 25, 640, 75], fill=LIGHT_PURPLE, outline=INK, width=2)
    d.text((235, 34), "a question about a page", font=f, fill=INK)
    d.text((665, 30), "+", font=font(34), fill=INK)
    d.rectangle([710, 20, 760, 85], fill=(255, 255, 255), outline=INK, width=2)
    for k in range(5):
        d.line([(718, 32 + k * 10), (752, 32 + k * 10)], fill=GRAY, width=2)
    d.text((780, 30), "the page that answers the question", font=f, fill=INK)
    total = sum(n for _, n, _ in TRAIN)         # the bar's widths; the total written is the paper's
    x0, x1, y0, y1 = 60, 1240, 200, 290
    x = x0
    spans = []
    for name, n, col in TRAIN:
        w = (x1 - x0) * n / total
        d.rectangle([x, y0, x + w, y1], fill=col, outline=INK, width=2)
        spans.append((x, x + w, name, n))
        x += w
    for k, (a, b, name, n) in enumerate(spans):
        cy = y1 + 40 if k % 2 == 0 else y1 + 110
        text_c(d, (a + b) / 2, cy, name, font(26))
        text_c(d, (a + b) / 2, cy + 32, f"{n:,}", font(26), fill=GRAY)
    d.text((60, 140), "pairs per source (the paper's Table 3)", font=font(32), fill=INK)
    acad = spans[3][1]
    d.line([(x0, 470), (acad - 6, 470)], fill=INK, width=3)
    text_c(d, (x0 + acad) / 2, 505, "train sets of academic datasets", font(28))
    d.line([(acad + 6, 470), (x1, 470)], fill=INK, width=3)
    text_c(d, (acad + x1) / 2, 505, "web-crawled PDF pages, with questions", font(28))
    text_c(d, (acad + x1) / 2, 545, "written by Claude 3 Sonnet", font(28))
    img.save(out)


# ---- 4. A batch: every question against every page ----

def batch_fig(out: Path) -> None:
    """The real 4 x 4 matrix of MaxSim scores: 4 questions against their 4 pages, the right pages on the diagonal."""
    b = batch()
    img, d = canvas(940)
    lx, cw, ch = 60, 175, 150
    gx = 540
    tw = 120
    for j, n in enumerate(b.ns):
        t = thumb(n, tw)
        cx = gx + j * cw + cw / 2
        img.paste(t, (int(cx - tw / 2), 30))
        d.rectangle([cx - tw / 2, 30, cx + tw / 2, 30 + t.height], outline=INK, width=2)
        text_c(d, cx, 30 + t.height + 25, f"page {n}", font(26))
    gy = 30 + int(tw * 1.29) + 60
    boxes = []
    for i, (q, _) in enumerate(BATCH):
        y = gy + i * ch
        for k, line in enumerate(wrap(d, q, font(26), gx - lx - 30)):
            d.text((lx, y + 18 + k * 32), line, font=font(26), fill=INK)
        for j in range(4):
            x = gx + j * cw
            d.rectangle([x, y, x + cw, y + ch], fill=(255, 255, 255), outline=INK, width=2)
            text_c(d, x + cw / 2, y + ch / 2, f"{b.M[i, j]:.2f}", font(34))
            if i == j:
                boxes.append((x + 4, y + 4, x + cw - 4, y + ch - 4))
    d = highlight(img, boxes)
    bottom = gy + 4 * ch
    note(d, gx, bottom + 30, ["the right pages: the diagonal,", "the highest score in every row"], f=font(28),
         step=38)
    arrow(d, gx + 450, bottom + 40, gx + 3 * cw + 12, gy + 4 * ch - 12)
    img.save(out)


# ---- 5. The right page against the best-scoring wrong page ----

def hardest_fig(out: Path) -> None:
    """Row 1 of the matrix: the right page's score s+ and the best-scoring wrong page's score s-."""
    b = batch()
    row = b.M[0]
    wrong = [j for j in range(4) if j != 0]
    h = max(wrong, key=lambda j: row[j])
    img, d = canvas(640)
    d.text((60, 30), f"“{BATCH[0][0]}”", font=font(30), fill=INK)
    gx, cw, ch, gy = 180, 230, 110, 290
    tw = 90
    for j, n in enumerate(b.ns):
        t = thumb(n, tw)
        cx = gx + j * cw + cw / 2
        img.paste(t, (int(cx - tw / 2), 100))
        d.rectangle([cx - tw / 2, 100, cx + tw / 2, 100 + t.height], outline=INK, width=2)
        d.text((cx + tw / 2 + 10, 100 + t.height - 34), f"page {n}", font=font(26), fill=INK)
    for j in range(4):
        x = gx + j * cw
        d.rectangle([x, gy, x + cw, gy + ch], fill=(255, 255, 255), outline=INK, width=2)
        text_c(d, x + cw / 2, gy + ch / 2, f"{row[j]:.2f}", font(36))
    d = highlight(img, [(gx + 4, gy + 4, gx + cw - 4, gy + ch - 4),
                        (gx + h * cw + 4, gy + 4, gx + (h + 1) * cw - 4, gy + ch - 4)])
    sym(d, 60, gy + ch + 60, ["s+", ": the right page's score"], font(30))
    arrow(d, 160, gy + ch + 55, gx + cw / 2, gy + ch + 6)
    sym(d, gx + h * cw - 260, gy + ch + 60, ["s-", ": the best-scoring wrong page's score"], font(30))
    arrow(d, gx + h * cw + cw / 2, gy + ch + 55, gx + h * cw + cw / 2, gy + ch + 6)
    d.text((60, 560), "The right page should score higher than the best-scoring wrong page.", font=font(32),
           fill=INK)
    img.save(out)


# ---- 6. The loss: softplus of s- minus s+ ----

def softplus_fig(out: Path) -> None:
    """softplus(s- - s+) = log(1 + exp(s- - s+)): near 0 when the right page wins by a margin, growing when a wrong page
    wins."""
    img, d = canvas(700)
    ox, oy, sx, sy = 650, 560, 85, 85          # origin and pixels per unit
    xs = np.linspace(-6.5, 6.5, 400)
    ys = np.log1p(np.exp(xs))
    pts = [(ox + x * sx, oy - y * sy) for x, y in zip(xs, ys) if oy - y * sy > 40]
    d.line([(ox - 6.6 * sx, oy), (ox + 6.6 * sx, oy)], fill=INK, width=2)
    d.line([(ox, oy + 10), (ox, 40)], fill=GRAY, width=2)
    for k in range(-6, 7, 2):
        d.line([(ox + k * sx, oy), (ox + k * sx, oy + 10)], fill=INK, width=2)
        text_c(d, ox + k * sx, oy + 32, str(k), font(26), fill=GRAY)
    d.line(pts, fill=SPECIAL, width=6)
    sym(d, ox - 50, oy + 62, ["s-", " \u2212 ", "s+"], font(30))
    d.text((ox + 20, 50), "loss", font=font(30), fill=INK)
    note(d, 60, 260, ["the right page ahead:", "loss near 0"], f=font(30), step=40)
    arrow(d, 200, 350, ox - 4.5 * sx, oy - math.log1p(math.exp(-4.5)) * sy - 12)
    note(d, 850, 120, ["a wrong page ahead:", "loss grows with the gap"], f=font(30), step=40)
    arrow(d, 1000, 210, ox + 4.2 * sx - 20, oy - math.log1p(math.exp(4.2)) * sy + 6)
    img.save(out)


# ---- 7. Gradients move only the trained parts ----

def gradients_fig(out: Path) -> None:
    """The loss's gradients flow back through the projection layer into the language model's LoRA adapters; the vision
    encoder is frozen."""
    img, d = canvas(760)
    m = model_diagram(d, img, trained=True)
    adapters = []
    for (x0, y0, x1, y1) in m.layers:
        a = (x1 + 8, y0 + 4, x1 + 44, y1 - 4)
        d.rectangle(a, fill=(255, 255, 255), outline=INK, width=2)
        adapters.append(a)
    loss = [1050, 520, 1240, 600]
    boxed(d, loss, (255, 255, 255), ["loss"], font(28))
    arrow(d, 1145, m.yq + 6, 1145, loss[1] - 6)
    d = highlight(img, adapters + [m.proj])
    text_c(d, (m.proj[0] + m.proj[2]) / 2, (m.proj[1] + m.proj[3]) / 2 - 18, "projection", font(28))
    text_c(d, (m.proj[0] + m.proj[2]) / 2, (m.proj[1] + m.proj[3]) / 2 + 18, "layer", font(28))
    # the gradients, in red, back from the loss
    d.line([(loss[0] - 6, 560), (905, 560), (905, m.proj[3] + 26)], fill=RED, width=4)
    arrow_red(d, 905, m.proj[3] + 26, 905, m.proj[3] + 6)
    d.line([(m.proj[0] - 4, 360), (770, 360)], fill=RED, width=4)
    d.line([(770, (adapters[0][1] + adapters[0][3]) / 2), (770, (adapters[-1][1] + adapters[-1][3]) / 2)], fill=RED,
           width=4)
    for a in adapters:
        arrow_red(d, 772, (a[1] + a[3]) / 2, a[2] + 4, (a[1] + a[3]) / 2)
    d.text((920, 440), "gradients", font=font(28), fill=RED)
    note(d, 470, 640, ["highlighted: the trained parts, the LoRA adapters (rank 32)", "and the projection layer"],
         f=font(28), step=38)
    note(d, 220, 260, ["not trained"], f=font(28))
    img.save(out)


def arrow_red(d, x0, y0, x1, y1):
    d.line([(x0, y0), (x1, y1)], fill=RED, width=4)
    v = np.array([x1 - x0, y1 - y0], dtype=float)
    v /= np.linalg.norm(v)
    n = np.array([-v[1], v[0]])
    tip = np.array([x1, y1])
    base = tip - 18 * v
    d.polygon([tuple(tip), tuple(base + 10 * n), tuple(base - 10 * n)], fill=RED)


# ---- 8. What the gradients do to the vectors ----

def pull_push_fig(out: Path) -> None:
    """A question token's vector moves toward its best match on the right page and away from its best match on the
    best-scoring wrong page. A sketch: the 128-value space drawn in 2 dimensions, with no values."""
    img, d = canvas(720)
    d.rectangle([60, 60, 1240, 600], outline=GRAY, width=2)
    d.text((80, 615), "the 128-value space, drawn in 2 dimensions", font=font(26), fill=GRAY)
    right = [(330, 200), (260, 290), (380, 330), (300, 420), (420, 230), (230, 180)]
    wrong = [(980, 210), (1060, 300), (930, 380), (1110, 430), (1000, 480), (900, 260)]
    q = (640, 300)
    rb, wb = right[2], wrong[5]
    d = highlight(img, [(rb[0] - 26, rb[1] - 26, rb[0] + 26, rb[1] + 26), (wb[0] - 26, wb[1] - 26, wb[0] + 26,
                                                                           wb[1] + 26)])
    for x, y in right:
        d.ellipse([x - 16, y - 16, x + 16, y + 16], fill=CELL, outline=INK, width=2)
    for x, y in wrong:
        d.ellipse([x - 16, y - 16, x + 16, y + 16], fill=TEXT_TOK, outline=INK, width=2)
    d.ellipse([q[0] - 20, q[1] - 20, q[0] + 20, q[1] + 20], fill=SPECIAL, outline=INK, width=2)
    text_c(d, q[0], q[1] - 48, "\u201crelay\u201d", font(30))
    arrow(d, q[0] - 30, q[1] + 8, rb[0] + 50, rb[1] - 2, width=4)
    arrow(d, q[0] + 28, q[1] - 4, q[0] + 150, q[1] - 22, width=4)
    note(d, 420, 380, ["toward the best match"], f=font(28))
    sym(d, 420, 418, ["on the right page: ", "s+", " rises"], font(28))
    note(d, 640, 120, ["away from the best match on the"], f=font(28))
    sym(d, 640, 158, ["hardest negative: ", "s-", " falls"], font(28))
    note(d, 100, 500, ["visual tokens of the right page"], f=font(28))
    note(d, 700, 530, ["visual tokens of the hardest negative"], f=font(28))
    img.save(out)


# ---- 9. After training, on real data ----

def after_fig(out: Path) -> None:
    """The trained model on page 200: the best match of "relay" and of "manual"."""
    r = real()
    S = sims200()
    picks = [3, 6]                                   # "relay", "manual"
    img, d = canvas(700)
    x0, y0, x1, y1 = 0, 280, 420, 560               # the part of page 200 shown, in the model's 672 x 868 pixels
    z = 1.9
    crop = page200().crop((x0, y0, x1, y1)).resize((int((x1 - x0) * z), int((y1 - y0) * z)))
    cx, cy = 440, 110
    boxes = []
    for i in picks:
        v = int(S[i].argmax()) - r.first
        rr, cc = divmod(v, r.cols)
        bx, by = cc * 28 - x0, rr * 28 - y0
        boxes.append((bx * z, by * z, (bx + 28) * z, (by + 28) * z))
    highlight(crop, boxes)
    img.paste(crop, (cx, cy))
    d = ImageDraw.Draw(img)
    d.rectangle([cx, cy, cx + crop.width, cy + crop.height], outline=INK, width=2)
    text_c(d, cx + crop.width / 2, cy + crop.height + 28, "part of page 200, enlarged", font(26), fill=GRAY)
    d.text((60, 40), "question token, best match on page 200", font=font(28), fill=GRAY)
    for k, (i, bx) in enumerate(zip(picks, boxes)):
        y = 150 + k * 150
        d.text((60, y - 22), f"“{r.tokens[i]}”", font=font(36), fill=INK)
        d.text((250, y - 22), f"{S[i].max():.2f}", font=font(36), fill=INK)
        arrow(d, 345, y, cx + bx[0] - 6, cy + (bx[1] + bx[3]) / 2)
    img.save(out)


FIGURES = [("tokens", tokens_fig), ("model", model_fig), ("pairs", pairs_fig), ("batch", batch_fig),
           ("hardest", hardest_fig), ("softplus", softplus_fig), ("gradients", gradients_fig),
           ("pull-push", pull_push_fig), ("after", after_fig)]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    names = sys.argv[2:]
    for name, fn in FIGURES:
        if not names or name in names:
            fn(out / f"chD-{name}.png")
