"""Chapter 4: one vector per page, one vector per question, and cosine similarity.

uv run similar.py "<question>"
"""
import sys

from mmsearch.model import Embedder
from mmsearch.pages import embed_corpus
from mmsearch.vectors import cosine, mean_vector

question = sys.argv[1]
embedder = Embedder()
pages = embed_corpus(embedder)

# One vector per page: the average of its cells' vectors.
page_vector = {p: mean_vector(pv.cells) for p, pv in pages.items()}
# One vector for the question: the average of its tokens' vectors.
q_vectors, tokens = embedder.embed_query(question)
q = mean_vector(q_vectors)

ranked = sorted(((cosine(q, v), p) for p, v in page_vector.items()), reverse=True)
print(f"question: {question}\n")
print("top 5 pages by cosine similarity:")
for score, p in ranked[:5]:
    print(f"  page {p:3d}  {score:.4f}")
rank = [p for _, p in ranked].index(200) + 1
print(f"\npage 200 is ranked {rank} of {len(ranked)}")
