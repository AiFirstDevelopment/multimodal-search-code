"""Chapter 3: what the model makes of one page.

uv run see.py 200
"""
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from mmsearch.corpus import CORPUS
from mmsearch.grid import draw_grid
from mmsearch.model import Embedder

page = int(sys.argv[1])
image = Image.open(CORPUS / "pages" / f"n{page:03d}.jpg").convert("RGB")
print(f"page {page}: {image.width} x {image.height} pixels")

start = time.time()
embedder = Embedder()
print(f"model loaded on {embedder.device} in {time.time() - start:.1f} s\n")

# 1. The processor: resize, then cut into 14 x 14-pixel squares.
batch = embedder.prepare([image])
_, h, w = batch["image_grid_thw"][0].tolist()
print("processor output:")
print(f"  pixel_values   {list(batch['pixel_values'].shape)}  (one row of numbers per 14 x 14 square)")
print(f"  image_grid_thw {batch['image_grid_thw'][0].tolist()}  ({h} x {w} squares = {h * 14} x {w * 14} pixels)")
print(f"  input_ids      {list(batch['input_ids'].shape)}  (the prompt: one placeholder token per cell, plus a few words)\n")

# 2. The model: one vector per 28 x 28-pixel cell, plus a few for the prompt.
start = time.time()
pv = embedder.embed_pages([image])[0]
print(f"model output ({time.time() - start:.1f} s):")
print(f"  {len(pv.vectors)} vectors of {pv.vectors.shape[1]} numbers")
print(f"  {pv.rows * pv.cols} cells ({pv.rows} rows x {pv.cols} columns) + {len(pv.vectors) - pv.rows * pv.cols} prompt tokens")
first = pv.cells[0]
print(f"  the first cell's vector starts {np.array2string(first[:6], precision=3)} ...")
print(f"  its length is {np.linalg.norm(first):.3f}")

out = Path("out")
out.mkdir(exist_ok=True)
path = out / f"p{page}_grid.png"
draw_grid(image, pv.rows, pv.cols).save(path)
print(f"\nthe page with its grid: {path}")
