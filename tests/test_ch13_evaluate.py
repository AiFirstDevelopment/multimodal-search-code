from pathlib import Path

from mmsearch.evaluate import load_golden, ndcg_at, recall_at


def test_recall():
    assert recall_at([5, 200, 7], [200], 1) == 0.0
    assert recall_at([5, 200, 7], [200], 3) == 1.0


def test_ndcg():
    assert ndcg_at([200, 1, 2], [200]) == 1.0
    assert abs(ndcg_at([1, 200, 2], [200]) - 1 / 1.5849625) < 1e-6   # rank 2 counts 1/log2(3)
    assert ndcg_at([1, 2, 3, 4, 5, 200], [200]) == 0.0               # outside the top 5


def test_golden_set_shape():
    golden = load_golden(Path(__file__).resolve().parent.parent / "evals" / "golden.jsonl")
    assert len(golden) == 21 and sum(g["exact"] for g in golden) == 8
