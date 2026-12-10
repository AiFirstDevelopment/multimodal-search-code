"""Chapters 5 to 7 and 11: embed every page image and store it in the vector database.

uv run ingest.py [--device mps|cuda|cpu] [--batch 4]
"""
import argparse
import time

import numpy as np
from qdrant_client import models

from mmsearch import store
from mmsearch.corpus import catalogue
from mmsearch.model import Embedder
from mmsearch.pages import load_image
from mmsearch.vectors import mean_vector, pool_grid

ap = argparse.ArgumentParser()
ap.add_argument("--device", help="mps, cuda or cpu (default: the best one there is)")
ap.add_argument("--batch", type=int, default=4, help="pages embedded at a time")
a = ap.parse_args()

start = time.time()
embedder = Embedder(a.device)
print(f"model {embedder.model.config.name_or_path} on {embedder.device}, loaded in {time.time() - start:.1f} s")

client = store.open_db()
store.create_collection(client)

entries = catalogue()
start = time.time()
for i in range(0, len(entries), a.batch):
    batch = entries[i:i + a.batch]
    # The model: page images in, one PageVectors per page out.
    vectors = embedder.embed_pages([load_image(e["n"]) for e in batch])
    # The database: one point per page, its id the page id.
    client.upsert(store.COLLECTION, [
        models.PointStruct(
            id=e["n"],
            vector={
                "pooled": mean_vector(pv.cells).tolist(),
                "cells": pv.vectors.tolist(),
                # the prompt's vectors, with the cells averaged 2 x 2
                "cells_small": np.vstack([
                    pv.vectors[:pv.first_cell],
                    pool_grid(pv.cells, pv.rows, pv.cols),
                    pv.vectors[pv.first_cell + pv.rows * pv.cols:],
                ]).tolist(),
            },
            payload=store.payload(e, pv.rows, pv.cols, pv.first_cell),
        )
        for e, pv in zip(batch, vectors)
    ])
    print(f"  pages {i + 1}-{i + len(batch)} of {len(entries)}  ({time.time() - start:.0f} s)")

seconds = time.time() - start
info = client.get_collection(store.COLLECTION)
print(f"\n{info.points_count} pages stored in {seconds:.0f} s ({seconds / len(entries):.1f} s a page)")
print("page 200's payload:", client.retrieve(store.COLLECTION, [200])[0].payload)
