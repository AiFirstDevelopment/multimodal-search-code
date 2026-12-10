"""Embedding every page of the corpus, kept on disk so it runs once."""
from pathlib import Path

import numpy as np
from PIL import Image

from .corpus import CORPUS, ROOT, catalogue
from . import storage
from .model import PageVectors

CACHE = ROOT / "data" / "embeddings"


def load_image(page: int) -> Image.Image:
    return Image.open(CORPUS / storage.key_for(page)).convert("RGB")


def embed_corpus(embedder, batch_size: int = 4) -> dict[int, PageVectors]:
    """Every page's vectors, from data/embeddings/ if already there, else from the model."""
    CACHE.mkdir(parents=True, exist_ok=True)
    pages = [p["n"] for p in catalogue() if p["n"] < 1000]  # the handbook pages
    todo = [p for p in pages if not (CACHE / f"n{p:03d}.npz").exists()]
    for i in range(0, len(todo), batch_size):
        chunk = todo[i:i + batch_size]
        for page, pv in zip(chunk, embedder.embed_pages([load_image(p) for p in chunk])):
            np.savez(CACHE / f"n{page:03d}.npz", vectors=pv.vectors, first_cell=pv.first_cell, rows=pv.rows, cols=pv.cols)
        print(f"  embedded {min(i + batch_size, len(todo))} of {len(todo)} pages")
    out = {}
    for p in pages:
        z = np.load(CACHE / f"n{p:03d}.npz")
        out[p] = PageVectors(z["vectors"], int(z["first_cell"]), int(z["rows"]), int(z["cols"]))
    return out
