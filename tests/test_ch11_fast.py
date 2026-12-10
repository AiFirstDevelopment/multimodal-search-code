import numpy as np

from mmsearch.vectors import pool_grid, to_int8


def test_pool_grid_averages_blocks():
    cells = np.zeros((3 * 4, 2))
    cells[:, 0] = 1.0
    pooled = pool_grid(cells, rows=3, cols=4)
    assert pooled.shape == (2 * 2, 2)          # 3 rows -> 2 blocks, 4 columns -> 2 blocks
    assert np.allclose(np.linalg.norm(pooled, axis=1), 1)


def test_int8_keeps_numbers_close():
    v = np.array([[0.5, -0.25, 0.1]])
    q, scale = to_int8(v)
    assert q.dtype == np.int8 and np.allclose(q * scale, v, atol=scale)
