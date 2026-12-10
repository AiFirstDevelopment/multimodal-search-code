"""The vector math, written out in numpy."""
import numpy as np


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity: 1 when two vectors point the same way, 0 when they are unrelated."""
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def mean_vector(vectors: np.ndarray) -> np.ndarray:
    """One vector standing for many: their average, scaled back to length 1."""
    m = vectors.mean(axis=0)
    return m / np.linalg.norm(m)


def maxsim(query: np.ndarray, page: np.ndarray) -> float:
    """MaxSim: for each query vector, its best cosine against any of the page's vectors, then the sum.

    All vectors have length 1, so a dot product is their cosine.
    """
    return float((query @ page.T).max(axis=1).sum())
