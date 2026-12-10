"""Chapter 13: measure retrieval on the golden set, five ways.

uv run eval.py
"""
import json
import time
from pathlib import Path

from mmsearch import keyword, store
from mmsearch.corpus import ocr_text, reading_text
from mmsearch.evaluate import load_golden, ndcg_at, recall_at
from mmsearch.model import Embedder
from mmsearch.vectors import mean_vector

golden = load_golden(Path("evals/golden.jsonl"))
embedder, client = Embedder(), store.open_db()
ocr, readings = ocr_text(), reading_text()


def by_keyword(docs):
    return lambda q, vectors: [int(p) for p, _ in keyword.search(docs, q, top_k=5)]


methods = {
    "page images, MaxSim (this book)": lambda q, v: [p for p, _ in store.search_cells(client, v)],
    "page images, one vector per page": lambda q, v: [p for p, _ in store.search_pooled(client, mean_vector(v))],
    "page images, two passes": lambda q, v: [p for p, _ in store.search_two_pass(client, v, mean_vector(v))],
    "OCR text, keyword search": by_keyword(ocr),
    "pages read into text, keyword search": by_keyword(readings),
}

start = time.time()
vectors = {g["id"]: embedder.embed_query(g["question"])[0] for g in golden}
rows, per_question = [], {}
for name, search in methods.items():
    r1 = r3 = nd = exact = 0.0
    for g in golden:
        ranked = search(g["question"], vectors[g["id"]])
        per_question.setdefault(g["id"], {})[name] = ranked[:5]
        r1 += recall_at(ranked, g["pages"], 1)
        r3 += recall_at(ranked, g["pages"], 3)
        nd += ndcg_at(ranked, g["pages"], 5)
        exact += recall_at(ranked, g["pages"], 3) if g["exact"] else 0
    n, n_exact = len(golden), sum(g["exact"] for g in golden)
    rows.append((name, r1 / n, r3 / n, nd / n, exact / n_exact))

print(f"{len(golden)} questions ({sum(g['exact'] for g in golden)} that hinge on an exact code or label)\n")
print(f"{'method':<40}{'recall@1':>9}{'recall@3':>9}{'nDCG@5':>8}{'codes@3':>9}")
for name, r1, r3, nd, ex in rows:
    print(f"{name:<40}{r1:>9.2f}{r3:>9.2f}{nd:>8.2f}{ex:>9.2f}")
print(f"\n{time.time() - start:.1f} s; no model API was called")
Path("runs").mkdir(exist_ok=True)
Path("runs/ch13-eval-per-question.json").write_text(json.dumps(per_question, indent=1) + "\n")
