import numpy as np

from mmsearch.vectors import cosine, mean_vector


def test_cosine_by_hand():
    a, b = np.array([1.0, 2.0, 2.0]), np.array([2.0, 0.0, 1.0])
    # dot = 2 + 0 + 2 = 4; lengths 3 and sqrt(5)
    assert abs(cosine(a, b) - 4 / (3 * 5 ** 0.5)) < 1e-9
    assert cosine(a, a) == 1.0 or abs(cosine(a, a) - 1) < 1e-9


def test_mean_vector_has_length_one():
    m = mean_vector(np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert np.allclose(m, [2 ** -0.5, 2 ** -0.5])
