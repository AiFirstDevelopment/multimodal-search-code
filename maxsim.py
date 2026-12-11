"""Chapter 6: MaxSim by hand on one page, then the same score from Qdrant.

uv run maxsim.py "<question>" 200
"""
import sys

import numpy as np

from mmsearch import store
from mmsearch.model import Embedder, PageVectors
from mmsearch.vectors import maxsim

question, page = sys.argv[1], int(sys.argv[2])
embedder = Embedder()
q, tokens = embedder.embed_query(question)
client = store.open_db()
# The page's vectors and payload, as stored by ingest.py.
point = client.retrieve(store.COLLECTION, [page], with_vectors=["cells"])[0]
rows, cols = point.payload["grid"]
pv = PageVectors(np.array(point.vector["cells"]), point.payload["first_cell"], rows, cols)

# Every query vector against every page vector: a table of cosines.
sims = q @ pv.vectors.T  # (query tokens, page vectors)
print(f"question: {question}")
print(f"{len(q)} query vectors x {len(pv.vectors)} page vectors = {sims.size:,} cosines\n")
print(f"{'token':<14}{'best cosine':>12}   where")
for token, row in zip(tokens, sims):
    best = int(row.argmax())
    if pv.first_cell <= best < pv.first_cell + pv.rows * pv.cols:
        # Name the cell the highlight would take: the best cell moved one column to the right (highlight.py).
        r, c = divmod(min(best - pv.first_cell + 1, pv.rows * pv.cols - 1), pv.cols)
        where = f"highlight's cell (best + 1 column): row {r}, column {c}"
    else:
        where = "a prompt token"
    print(f"{token:<14}{row.max():>12.4f}   {where}")
print(f"{'sum':<14}{sims.max(axis=1).sum():>12.4f}   <- MaxSim for page {page}\n")

print(f"numpy MaxSim : {maxsim(q, pv.vectors):.4f}")
for p, score in store.search_cells(client, q, top_k=40):
    if p == page:
        print(f"Qdrant score : {score:.4f}")
