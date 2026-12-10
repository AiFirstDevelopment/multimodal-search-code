"""Measuring retrieval: did the right page come back, and how high?"""
import json
import math
from pathlib import Path


def load_golden(path: Path) -> list[dict]:
    """The golden set: each question with the pages that answer it."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def recall_at(ranked: list[int], relevant: list[int], k: int) -> float:
    """1 if any page that answers the question is in the top k, else 0."""
    return 1.0 if set(ranked[:k]) & set(relevant) else 0.0


def ndcg_at(ranked: list[int], relevant: list[int], k: int = 5) -> float:
    """nDCG@k, as the ViDoRe benchmark scores page retrieval: a right page counts 1/log2(rank + 1),
    summed over the top k, divided by the best possible sum. 1 means the right pages came first."""
    dcg = sum(1 / math.log2(i + 2) for i, p in enumerate(ranked[:k]) if p in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal
