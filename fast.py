"""Chapter 11: making it fast: fewer vectors, a two-pass search, smaller numbers.

uv run fast.py "<question>"
"""
import sys
import time

import numpy as np

from mmsearch import store
from mmsearch.model import Embedder
from mmsearch.vectors import maxsim, mean_vector, to_int8

question = sys.argv[1]
q, _ = Embedder().embed_query(question)
client = store.open_db()


def timed(label, fn, repeat=20):
    fn()
    start = time.perf_counter()
    for _ in range(repeat):
        hits = fn()
    ms = (time.perf_counter() - start) / repeat * 1000
    print(f"{label:<44}{ms:7.2f} ms   " + "  ".join(f"{p}" for p, _ in hits))
    return hits


# At 40 pages, local mode compares the query with every page whichever way we ask, so the times are close.
# The savings show at millions of pages, on a Qdrant server, where the first pass uses an approximate index.
print(f"question: {question}\n")
print(f"{'search':<44}{'time':>10}   top 5 pages")
p200 = client.retrieve(store.COLLECTION, [200], with_vectors=["cells", "cells_small"])[0].vector
n_full, n_small = len(p200["cells"]), len(p200["cells_small"])
timed(f"1. MaxSim over all {n_full} vectors per page", lambda: store.search_cells(client, q))
timed(f"2. MaxSim over 2 x 2 averages ({n_small} per page)", lambda: store.search_cells(client, q, using="cells_small"))
timed("3. two passes: 1 vector, then MaxSim on 10", lambda: store.search_two_pass(client, q, mean_vector(q)))

# 4. Smaller numbers, in numpy: every page's vectors as 1-byte whole numbers.
points, _ = client.scroll(store.COLLECTION, limit=100, with_vectors=["cells"])
pages = {p.id: np.array(p.vector["cells"], dtype=np.float32) for p in points}
small = {p: to_int8(v) for p, v in pages.items()}
qi, qs = to_int8(q)


def int8_search():
    scores = {p: float((qi.astype(np.int32) @ v.astype(np.int32).T).max(axis=1).sum()) * qs * s for p, (v, s) in small.items()}
    return sorted(scores.items(), key=lambda x: -x[1])[:5]


timed("4. MaxSim on 1-byte numbers (numpy)", int8_search, repeat=5)

full = sum(v.nbytes for v in pages.values())
print(f"\nstorage for {len(pages)} pages: {full / 1e6:.1f} MB as 4-byte numbers, "
      f"{full / 4 / 1e6:.1f} MB as 1-byte numbers, {full / n_full * n_small / 1e6:.1f} MB as 2 x 2 averages")
client.close()
