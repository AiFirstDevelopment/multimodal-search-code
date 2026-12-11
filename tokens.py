"""Chapter 0: the exact input the processor builds for a page and for a query, and the vectors the model returns.

uv run tokens.py 200 "descent engine manual start relay"
"""
import sys

import numpy as np

from mmsearch import store
from mmsearch.highlight import ADDED
from mmsearch.model import Embedder
from mmsearch.pages import load_image

page, question = int(sys.argv[1]), sys.argv[2]
embedder = Embedder()
processor, tokenizer = embedder.processor, embedder.processor.tokenizer


def show(ids: list[int], start: int, end: int) -> None:
    """Print positions start .. end - 1: the position, the token id and the token's text."""
    for i in range(start, end):
        print(f"  {i:>4}  {ids[i]:>6}  {tokenizer.decode([ids[i]])!r}")


# The page: the processor fills in a fixed text around the image.
print(f"the processor's text for every page:\n  {processor.visual_prompt_prefix!r}\n")
pv = embedder.embed_pages([load_image(page)])[0]
batch = embedder.prepare([load_image(page)])
ids = batch["input_ids"][0].tolist()
cells = pv.rows * pv.cols
first, last = pv.first_cell, pv.first_cell + cells
print(f"page {page}: {len(ids)} input positions")
print(f"before the cells ({first}):")
show(ids, 0, first)
print(f"the cells ({cells} copies of token {ids[first]} {tokenizer.decode([ids[first]])!r}, "
      f"one per cell, {pv.rows} rows of {pv.cols}, row by row), positions {first} .. {last - 1}:")
show(ids, first, first + 2)
print("  ...")
show(ids, last - 1, last)
print(f"after the cells ({len(ids) - last}):")
show(ids, last, len(ids))
print(f"vectors the model returns: {len(pv.vectors)} of {pv.vectors.shape[1]} numbers, one per input position")
print(f"first_cell = {pv.first_cell}: vectors {first} .. {last - 1} are the cells\n")

# The query: the processor adds a prefix, ten padding tokens and a line break.
text = processor.query_prefix + question + processor.query_augmentation_token * 10 + "\n"
print(f"the processor's text for the query:\n  {text!r}\n")
q = processor(text=[question], return_tensors="pt")
qids = q["input_ids"][0].tolist()
vectors, _ = embedder.embed_query(question)
print(f"query: {len(qids)} input positions")
show(qids, 0, len(qids))
print(f"vectors the model returns: {len(vectors)}, one per input position")

# Downstream: the page as Qdrant stores it, and where each query token's best match lands.
client = store.open_db()
point = client.retrieve(store.COLLECTION, [page], with_vectors=["cells"])[0]
stored = np.array(point.vector["cells"])
fc = point.payload["first_cell"]
rows, cols = point.payload["grid"]
print(f"\nstored in Qdrant, point {page}: {len(stored)} vectors, payload first_cell = {fc}, grid = {rows} x {cols}")
labels = [tokenizer.decode([i]) for i in ids]
query_tokens = [tokenizer.decode([i]) for i in qids]
best = (vectors @ stored.T).argmax(axis=1)
print(f"{'query token':<16}{'best match among all ' + str(len(stored)):<28}")
for t, b in zip(query_tokens, best):
    where = f"cell {b - fc} (position {b})" if fc <= b < fc + rows * cols else f"instruction token {labels[b]!r} (position {b})"
    print(f"  {t!r:<16}{where}")
kept = [t for t in embedder.embed_query(question)[1] if t not in ADDED]
print(f"the highlight drops the added tokens, keeps {kept}, and searches only vectors {fc} .. {fc + rows * cols - 1}"
      f" ({rows * cols} cells)")

# The instruction's vectors on every stored page: the 4 before the cells, then the 7 after.
points, _ = client.scroll(store.COLLECTION, limit=1000, with_vectors=["cells"], with_payload=True)
before = np.array([np.array(p.vector["cells"])[:p.payload["first_cell"]] for p in points])
after = np.array([np.array(p.vector["cells"])[-7:] for p in points])
print(f"\nall {len(points)} stored pages: the {before.shape[1]} vectors before the cells differ from page to page by at most "
      f"{np.abs(before - before[0]).max():.4f} (the same on every page)")
cos = np.einsum("pkd,kd->pk", after[1:], after[0])
print(f"the 7 vectors after the cells, cosine with the first page's, lowest per position: "
      f"{' '.join(f'{x:.3f}' for x in cos.min(axis=0))} (they differ with the page)")

# Where "Query" and ":" find their best match on every stored page.
for k in (0, 1):
    hits = [(np.array(p.vector["cells"]) @ vectors[k]) for p in points]
    where = {int(h.argmax()) for h in hits}
    print(f"{query_tokens[k]!r}: best match at position(s) {sorted(where)} on all {len(points)} pages, "
          f"cosine {min(h.max() for h in hits):.4f} to {max(h.max() for h in hits):.4f}")
client.close()
