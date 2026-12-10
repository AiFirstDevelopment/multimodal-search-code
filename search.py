"""Chapters 5 and 6: search the vector database.

uv run search.py "<query>" [--from 190 --to 210]   MaxSim over every vector of each page (chapter 6)
uv run search.py "<query>" --pooled               cosine with each page's one average vector (chapter 5)
"""
import argparse

from mmsearch import store
from mmsearch.model import Embedder
from mmsearch.vectors import mean_vector

ap = argparse.ArgumentParser()
ap.add_argument("query")
ap.add_argument("--from", dest="from_page", type=int)
ap.add_argument("--to", dest="to_page", type=int)
ap.add_argument("--pooled", action="store_true")
a = ap.parse_args()

q_vectors, _ = Embedder().embed_query(a.query)
client = store.open_db()
print(f"query: {a.query}" + (f"  (pages {a.from_page} to {a.to_page})" if a.from_page or a.to_page else ""))
if a.pooled:
    hits = store.search_pooled(client, mean_vector(q_vectors), from_page=a.from_page, to_page=a.to_page)
else:
    hits = store.search_cells(client, q_vectors, from_page=a.from_page, to_page=a.to_page)
for page, score in hits:
    print(f"  page {page:3d}  {score:.4f}")
