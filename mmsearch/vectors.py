"""The vector math, written out in numpy."""
import numpy as np


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity: 1 when two vectors point the same way, 0 when they are unrelated."""
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def mean_vector(vectors: np.ndarray) -> np.ndarray:
    """One vector standing for many: their average, scaled back to length 1."""
    m = vectors.mean(axis=0)
    return m / np.linalg.norm(m)
