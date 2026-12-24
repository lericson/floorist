"""polylines.nb_isclose: numba overloads of np.isclose and np.allclose."""

import numpy as np

from polylines import nb_isclose  # noqa: F401 (registers the numba overloads)

def test_nb_isclose():
    from numba import njit
    @njit
    def both(a, b):
        return (np.isclose(a, b), np.allclose(a, b))
    isclose = njit(lambda a, b: np.isclose(a, b))
    allclose = njit(lambda a, b: np.allclose(a, b))
    assert both(0.0, 0.0) == (True,  True)
    assert both(1.0, 0.0) == (False, False)
    assert isclose(np.r_[0.0, 1.0], 0.0).tolist() == [True, False]
    assert not allclose(np.r_[0.0, 1.0], 0.0)
