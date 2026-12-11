"""Appendix C: a label split by a cell edge. Experiments on page 200.

uv run split.py                  every experiment, on the Mac's GPU (MPS), as the rest of the book runs
uv run split.py --device cpu     experiments 1 to 3 only, on the CPU with full-size (32-bit) numbers

1. Where the grid's lines fall around the labels K7 and K3.
2. The same page embedded three times: does a vector change from run to run?
3. K7 painted white: how much each cell's vector changes, cells that never held K7's pixels included;
   and, to compare, one dark pixel added far from K7.
4. The queries "K7" and "K3": each token's cosine with every cell around the two labels, and page 200's rank.
5. The highlight's words, "K7 MANUAL DES ENG START": each token's best cell, and the box.
6. Page 200 moved a few pixels at a time, so that cell edges cut through K7: page 200's rank for three queries,
   and whether the highlight's box still holds K7.
Prints every number the appendix quotes and saves its pictures in out/split/.
"""
import argparse
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import transformers
from huggingface_hub import try_to_load_from_cache
from PIL import Image, ImageDraw, ImageFont

from mmsearch.highlight import box_cells, matched_cells
from mmsearch.model import MODEL_ID, Embedder
from mmsearch.pages import load_image
from mmsearch.split import (around, box_holds, cells_under, change, ink_box, ink_lost, ink_per_cell, moved, moves,
                             rank, rings)

ap = argparse.ArgumentParser()
ap.add_argument("--device", choices=["mps", "cuda", "cpu"])
args = ap.parse_args()

PAGE = 200
OUT = Path("out/split")
OUT.mkdir(parents=True, exist_ok=True)
# Windows on the 1,200 x 1,533 page inside which each label's dark pixels are measured.
K7_WINDOW, K3_WINDOW = (480, 296, 500, 312), (372, 388, 392, 404)
CONTROL_PIXEL = (1100, 1400)     # on blank paper near the bottom right corner
LOOK_FOR = "K7 MANUAL DES ENG START"
QUESTION = "Which relay handles a manual start of the descent engine?"
ROWS, COLS = range(4, 10), range(5, 12)   # the part of the page the pictures show
WIDE_ROWS, WIDE_COLS = range(3, 12), range(4, 15)   # and the pictures of the highlight's box

started = time.time()
embedder = Embedder(args.device)
revision = Path(try_to_load_from_cache(MODEL_ID, "config.json")).parent.name
print(f"date        {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
print(f"model       {MODEL_ID}, revision {revision}")
print(f"libraries   torch {torch.__version__}, transformers {transformers.__version__}, Python {sys.version.split()[0]}")
print(f"machine     {platform.platform()}, {platform.processor()}")
print(f"device      {embedder.device}, numbers {embedder.model.dtype}")
print(f"model loaded in {time.time() - started:.1f} s\n")

page = load_image(PAGE)
gray = np.array(page.convert("L"))
W, H = page.size
ROWS_N, COLS_N = 31, 24
CW, CH = W / COLS_N, H / ROWS_N
# Pictures from a CPU run get their own names, so they never replace the GPU run's.
SUFFIX = "" if embedder.device != "cpu" else "-cpu"
FONT = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 22)


def embed(image: Image.Image):
    return embedder.embed_pages([image])[0]


def section(title: str) -> float:
    print(f"== {title}")
    return time.time()


def done(t0: float) -> None:
    print(f"   ({time.time() - t0:.1f} s)\n")


def grid_rows(values: np.ndarray, fmt: str = "7.4f") -> None:
    """Print values for the cells the pictures show, a row of the grid a line."""
    print("          " + "".join(f"  col {c:<3}" for c in COLS))
    for r in ROWS:
        print(f"   row {r:<2}" + "".join(f"  {values[r, c]:{fmt}}" for c in COLS))


def picture(image, values=None, ink=(), box=None, numbers=True, scale=3, rows=ROWS, cols=COLS):
    """The cells in rows x cols, enlarged `scale` times, outlined in red; each shaded by `values` (darker is
    larger) with its value printed, or else with its cell number; `ink` boxes in green; `box`, a box in cells
    (top, left, bottom, right), in thick black."""
    left, top = cols[0] * CW, rows[0] * CH
    img = image.convert("RGB").crop((round(left), round(top), round((cols[-1] + 1) * CW), round((rows[-1] + 1) * CH)))
    img = img.resize((img.width * scale, img.height * scale), Image.LANCZOS)
    cw, ch = CW * scale, CH * scale

    def xy(x, y):
        return (x - round(left)) * scale, (y - round(top)) * scale

    if values is not None:
        shade = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(shade)
        top_v = max(values[r, c] for r in rows for c in cols)
        for r in rows:
            for c in cols:
                a = int(190 * max(0.0, values[r, c]) / top_v)
                d.rectangle((*xy(c * CW, r * CH), *xy((c + 1) * CW, (r + 1) * CH)), fill=(40, 90, 230, a))
        img = Image.alpha_composite(img.convert("RGBA"), shade).convert("RGB")
    d = ImageDraw.Draw(img)
    for r in rows:
        for c in cols:
            x0, y0 = xy(c * CW, r * CH)
            d.rectangle((x0, y0, x0 + cw, y0 + ch), outline=(220, 40, 40), width=2)
            if values is not None and numbers:
                d.rectangle((x0 + 3, y0 + ch - 29, x0 + 62, y0 + ch - 4), fill=(255, 255, 255))
                d.text((x0 + 5, y0 + ch - 28), f"{values[r, c]:.2f}", fill=(0, 0, 0), font=FONT)
            elif numbers:
                d.text((x0 + 5, y0 + 3), f"{r * COLS_N + c}", fill=(150, 0, 0), font=FONT)
    for b in ink:
        d.rectangle((*xy(b[0] - 1, b[1] - 1), *xy(b[2] + 1, b[3] + 1)), outline=(0, 150, 0), width=4)
    if box is not None:
        t, l, b, r = box
        d.rectangle((*xy(l * CW, t * CH), *xy(r * CW, b * CH)), outline=(0, 0, 0), width=9)
    return img


def where(cell: int) -> str:
    return f"cell {cell} (row {cell // COLS_N}, column {cell % COLS_N})"


# 1. The grid around the labels.
t0 = section("1. the grid around K7 and K3")
k7, k3 = ink_box(gray, K7_WINDOW), ink_box(gray, K3_WINDOW)
print(f"page {PAGE}: {W} x {H} pixels, {ROWS_N} rows x {COLS_N} columns of cells, each {CW:.2f} x {CH:.2f} pixels")
for name, b in (("K7", k7), ("K3", k3)):
    print(f"{name}'s dark pixels: x {b[0]} to {b[2] - 1}, y {b[1]} to {b[3] - 1} (inclusive); in "
          + " and ".join(where(c) for c in cells_under(b, ROWS_N, COLS_N, W, H)))
r, c = divmod(153, COLS_N)
print(f"cell 153 runs x {c * CW:.1f} to {(c + 1) * CW:.1f}, y {r * CH:.1f} to {(r + 1) * CH:.1f}: K7 is "
      f"{(c + 1) * CW - k7[2]:.1f} px from its right edge and {k7[1] - r * CH:.1f} px from its top edge")
print(f"the edge between rows 7 and 8 is at y {8 * CH:.1f}: it cuts K3, {8 * CH - k3[1]:.1f} px of K3 above it "
      f"and {k3[3] - 8 * CH:.1f} px below")
picture(page, ink=[k7, k3]).save(OUT / f"grid{SUFFIX}.png")
done(t0)

# 2. The same page three times.
t0 = section("2. the same page embedded three times")
runs = [embed(page) for _ in range(3)]
base = runs[0]
print(f"largest change in any of the {ROWS_N * COLS_N} cells' vectors (1 - cosine) between runs: "
      f"{max(change(runs[0].cells, x.cells).max() for x in runs[1:]):.2e}")
done(t0)

# 3. K7 painted white, and a one-pixel change far away to compare.
t0 = section("3. K7 painted white; one dark pixel added far away")
erased = page.copy()
ImageDraw.Draw(erased).rectangle((k7[0] - 1, k7[1] - 1, k7[2], k7[3]), fill="white")
dotted = page.copy()
dotted.putpixel(CONTROL_PIXEL, (0, 0, 0))
order = np.arange(ROWS_N * COLS_N)
for name, image in (("K7 painted white", erased), (f"one dark pixel at {CONTROL_PIXEL}", dotted)):
    ch_ = change(base.cells, embed(image).cells)
    print(f"{name}: change in each cell's vector, 1 - cosine with the page as scanned")
    grid_rows(ch_.reshape(ROWS_N, COLS_N))
    for d, n, mean, top in rings(ch_, ROWS_N, COLS_N, 153, up_to=4):
        label = f"{d} cells from cell 153" if d <= 4 else "5 or more cells away"
        print(f"   {label:<24} {n:3d} cells: mean {mean:.4f}, largest {top:.4f}")
    print(f"   cells changed by more than 0.01: {(ch_ > 0.01).sum()}, by more than 0.1: {(ch_ > 0.1).sum()}; "
          f"largest {ch_.max():.4f} at {where(int(ch_.argmax()))}")
    far = np.array([d >= 5 for d in np.maximum(abs(order // COLS_N - 6), abs(order % COLS_N - 9))])
    print(f"   largest 5 or more cells away: {ch_[far].max():.4f} at {where(int(order[far][ch_[far].argmax()]))}; "
          f"cell 375: {ch_[375]:.4f}; cells 175, 199 and 200 (around K3): {ch_[175]:.4f}, {ch_[199]:.4f}, {ch_[200]:.4f}")
    print(f"   cell 153 {ch_[153]:.4f}; above it, 129: {ch_[129]:.4f}; left, 152: {ch_[152]:.4f}; "
          f"right, 154: {ch_[154]:.4f}; below, 177: {ch_[177]:.4f}")
    if image is erased:
        erase_change = ch_
        picture(page, ch_.reshape(ROWS_N, COLS_N), ink=[k7]).save(OUT / f"erase{SUFFIX}.png")


def image_encoder(image: Image.Image) -> np.ndarray:
    """The image encoder's output for each cell, before the language model, scaled to length 1."""
    batch = embedder.prepare([image])
    with torch.no_grad():
        out = embedder.model.vlm.visual(batch["pixel_values"], grid_thw=batch["image_grid_thw"], return_dict=True)
    v = out.pooler_output.float().cpu().numpy()
    return v / np.linalg.norm(v, axis=1, keepdims=True)


enc_page = image_encoder(page)
for name, image in (("K7 painted white", erased), (f"one dark pixel at {CONTROL_PIXEL}", dotted)):
    enc = change(enc_page, image_encoder(image))
    print(f"the image encoder's output alone (before the language model), {name}: 1 - cosine")
    grid_rows(enc.reshape(ROWS_N, COLS_N))
    print(f"   cells changed by more than 0.01: {(enc > 0.01).sum()}, of them before cell 153 in the row-by-row "
          f"order: {((enc > 0.01) & (order < 153)).sum()}; cell 129 (above K7) {enc[129]:.4f}, "
          f"cell 154 (right of K7) {enc[154]:.4f}")
done(t0)

if embedder.device == "cpu":
    print(f"total {time.time() - started:.0f} s")
    sys.exit()

from mmsearch import store  # noqa: E402  (the stored pages were embedded on the GPU)

client = store.open_db()


def scores_with(pv, query: str) -> dict[int, float]:
    """Every stored image's MaxSim for `query`, page 200's computed from `pv` in place of its stored vectors."""
    qv, _ = embedder.embed_query(query)
    scores = dict(store.search_cells(client, qv, top_k=42))
    scores[PAGE] = float((qv @ pv.vectors.T).max(axis=1).sum())
    return scores


# 4. The queries "K7" and "K3".
t0 = section('4. the queries "K7" and "K3"')
for query in ("K7", "K3"):
    q, tokens = embedder.embed_query(query)
    sims = q @ base.cells.T
    print(f'"{query}": {len(tokens)} tokens: {tokens}')
    pad = [i for i, t in enumerate(tokens) if t == "<|endoftext|>"]
    for i in [tokens.index("K"), tokens.index(query[1]), pad[0]]:
        s = sims[i].reshape(ROWS_N, COLS_N)
        best = int(sims[i].argmax())
        print(f"token {tokens[i]!r} (position {i}): best {where(best)}, cosine {sims[i].max():.4f}; "
              f"near K7: 153 {s[6, 9]:.4f}, 129 {s[5, 9]:.4f}, 154 {s[6, 10]:.4f}; "
              f"near K3: 175 {s[7, 7]:.4f}, 199 {s[8, 7]:.4f}, 198 {s[8, 6]:.4f}")
        every = q[i] @ base.vectors.T   # all the page's vectors, the 11 of the instruction included
        b = int(every.argmax())
        is_cell = base.first_cell <= b < base.first_cell + ROWS_N * COLS_N
        print(f"   best among all {len(every)} vectors: position {b}, "
              + (where(b - base.first_cell) if is_cell else "an instruction vector") + f", cosine {every.max():.4f}")
        if query == "K7":
            grid_rows(s, "7.3f")
            name = {"K": "k", "7": "7"}.get(tokens[i], "pad")
            picture(page, s, ink=[k7, k3]).save(OUT / f"query-{name}{SUFFIX}.png")
    print(f"the {len(pad)} padding tokens' best cells: {sorted({int(sims[i].argmax()) for i in pad})}; "
          f"best among all {len(base.vectors)} vectors at positions "
          f"{sorted({int((q[i] @ base.vectors.T).argmax()) for i in pad})}")
    for i in (0, 1):
        print(f"   {tokens[i]!r}: best among all {len(base.vectors)} vectors at position "
              f"{int((q[i] @ base.vectors.T).argmax())}, cosine {(q[i] @ base.vectors.T).max():.4f}")
    scores = scores_with(base, query)
    top = sorted(scores, key=scores.get, reverse=True)[:3]
    print(f'page 200 for "{query}": rank {rank(scores, PAGE)} of {len(scores)}, MaxSim {scores[PAGE]:.4f}; '
          f"top 3: {', '.join(f'page {p} {scores[p]:.4f}' for p in top)}")
done(t0)


# 5. The highlight.
def highlight(pv):
    q, tokens = embedder.embed_query(LOOK_FOR)
    return q, tokens, box_cells(matched_cells(q, tokens, pv), pv.rows, pv.cols)


t0 = section(f'5. the highlight for "{LOOK_FOR}" on the page as scanned')
q, tokens, hb = highlight(base)
for t, v in zip(tokens, q):
    if t in ("K", "7", "MANUAL", "DES", "ENG", "START"):
        best = int((v @ base.cells.T).argmax())
        print(f"   {t!r:<9} best {where(best)}, the highlight takes {where(min(best + 1, 743))}")
print(f"the box: rows {hb[0]} to {hb[2] - 1}, columns {hb[1]} to {hb[3] - 1}; holds K7: {box_holds(hb, CW, CH, k7)}")
picture(page, ink=[k7], box=hb, numbers=False, rows=WIDE_ROWS, cols=WIDE_COLS).save(OUT / f"highlight-0-0{SUFFIX}.png")
done(t0)

# 6. Moving the page so that cell edges cut K7.
t0 = section("6. page 200 moved so that cell edges cut K7")
# Right and up only: those moves push no dark pixel off page 200. Across one whole cell each way, 2 pixels a step,
# so the cell edges fall at every place across K7; then a few moves both ways, where four cells meet on K7.
MOVES = moves()
print(f"{len(MOVES)} moves; each row: the move (x right, y down, in pixels), the dark pixels it pushes off the page, "
      "the cells K7 is in (with how many of its dark pixels each holds), page 200's rank (and MaxSim) among the 42 images for three queries, "
      "the best cosine of the tokens K and 7 of \"K7\" within one cell of K7, and the highlight's box")
print(f"{'move':<10}{'lost':>5}  {'K7 in cells: dark pixels':<34}{'K7':<13}{'question':<14}{'look-for':<14}"
      f"{'K / 7 near':<15}box (rows, columns)  holds K7")
kq, ktok = embedder.embed_query("K7")
ki, si = ktok.index("K"), ktok.index("7")
results = []
for dx, dy in MOVES:
    img = moved(page, dx, dy)
    box = (k7[0] + dx, k7[1] + dy, k7[2] + dx, k7[3] + dy)
    pv = base if (dx, dy) == (0, 0) else embed(img)
    under = cells_under(box, ROWS_N, COLS_N, W, H)
    near = around(under, ROWS_N, COLS_N)
    s = kq @ pv.cells.T
    ranks = [(rank(sc, PAGE), sc[PAGE]) for sc in (scores_with(pv, x) for x in ("K7", QUESTION, LOOK_FOR))]
    _, _, hb = highlight(pv)
    holds = box_holds(hb, CW, CH, box)
    split_ink = ink_per_cell(gray, k7, ROWS_N, COLS_N, dx, dy)
    results.append((dx, dy, len(split_ink) > 1, ranks, holds, s[si][near].max()))
    print(f"{f'({dx}, {dy})':<10}{ink_lost(gray, dx, dy):>5}  "
          f"{', '.join(f'{c}: {n}' for c, n in split_ink.items()):<34}"
          + "".join(f"{f'{r} ({v:.2f})':<{w}}" for (r, v), w in zip(ranks, (13, 14, 14)))
          + f"{f'{s[ki][near].max():.3f} / {s[si][near].max():.3f}':<15}"
          + f"{f'{hb[0]}-{hb[2] - 1}, {hb[1]}-{hb[3] - 1}':<21}{holds}")
    if (dx, dy) in ((10, 0), (14, 0), (0, -8), (14, -8)):
        picture(img, box=hb, numbers=False, rows=WIDE_ROWS, cols=WIDE_COLS).save(OUT / f"highlight-{dx}-{dy}{SUFFIX}.png")
cut = [x for x in results if x[2]]
whole = [x for x in results if not x[2]]
for name, group in (("an edge cuts K7", cut), ("K7 inside one cell", whole)):
    print(f"moves where {name}: {len(group)}")
    for k, query in enumerate(("K7", "question", "look-for")):
        rs = [x[3][k][0] for x in group]
        ms = [x[3][k][1] for x in group]
        print(f"   page 200's rank for {query:<9}: best {min(rs)}, worst {max(rs)}, rank 1 in {rs.count(1)}; "
              f"MaxSim mean {np.mean(ms):.2f}, lowest {min(ms):.2f}, highest {max(ms):.2f}")
    print(f"   best cosine of the token 7 of \"K7\" within one cell of K7: mean {np.mean([x[5] for x in group]):.3f}")
    print(f"   the highlight's box holds K7 in {sum(x[4] for x in group)} of {len(group)}")
client.close()
done(t0)
print(f"total {time.time() - started:.0f} s")
