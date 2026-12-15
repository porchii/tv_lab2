import numpy as np

import lab2


def test_empirical_cdf():
    values = np.array([1.0, 2.0, 3.0])
    grid = np.array([0.0, 1.0, 2.5, 4.0])
    np.testing.assert_allclose(
        lab2.empirical_cdf(values, grid),
        np.array([0.0, 1 / 3, 2 / 3, 1.0]),
    )


def test_exponential_tail_condition():
    alpha = 1.7
    x = 100.0
    tail = np.exp(-alpha * x)
    tail_condition = np.exp(alpha * x) * tail
    assert np.isclose(tail_condition, 1.0)
