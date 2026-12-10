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


def pool_grid(cells: np.ndarray, rows: int, cols: int, size: int = 2) -> np.ndarray:
    """Fewer vectors: average each size x size block of neighbouring cells into one vector of length 1."""
    grid = cells.reshape(rows, cols, -1)
    out = []
    for r in range(0, rows, size):
        for c in range(0, cols, size):
            out.append(mean_vector(grid[r:r + size, c:c + size].reshape(-1, grid.shape[-1])))
    return np.array(out)


def to_int8(vectors: np.ndarray) -> tuple[np.ndarray, float]:
    """Smaller numbers: each number as a whole number from -127 to 127 (1 byte instead of 4), and the scale."""
    scale = float(np.abs(vectors).max()) / 127
    return np.round(vectors / scale).astype(np.int8), scale
