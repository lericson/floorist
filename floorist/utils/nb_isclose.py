"Fixed np.isclose and np.allclose for Numba"


import numpy as np
from numba.core.extending import overload, register_jitable  # type: ignore


@register_jitable
def _isclose_scalars(a, b, rtol, atol, equal_nan):
    a_isnan = np.isnan(a)
    b_isnan = np.isnan(b)

    if a_isnan != b_isnan:
        return False

    if a_isnan and b_isnan:
        return equal_nan

    if np.isinf(a) or np.isinf(b):
        return a == b

    return np.abs(a - b) <= atol + rtol * np.abs(b * 1.0)


@overload(np.allclose)
def np_allclose(a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
    def impl(a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
        for av, bv in np.nditer((a, b)):
            if not _isclose_scalars(av.item(), bv.item(), rtol=rtol,
                                    atol=atol, equal_nan=equal_nan):
                return False
        return True
    return impl


@overload(np.isclose)
def np_isclose(a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
    def impl(a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
        ab, ba = np.broadcast_arrays(a, b)
        c = np.empty(ab.shape, dtype=np.bool_)
        for av, bv, cv in np.nditer((ab, ba, c)):
            cv[()] = _isclose_scalars(av.item(), bv.item(), rtol=rtol,
                                      atol=atol, equal_nan=equal_nan)
        return c
    return impl


@(lambda f: f())
def _selftest():
    from numba import njit  # type: ignore
    @njit
    def both(a, b):
        return (np.isclose(a, b), np.allclose(a, b))
    isclose = njit(lambda a, b: np.isclose(a, b))
    allclose = njit(lambda a, b: np.allclose(a, b))
    assert both(0.0, 0.0) == (True,  True)
    assert both(1.0, 0.0) == (False, False)
    assert isclose(np.r_[0.0, 1.0], 0.0).tolist() == [True, False]
    assert not allclose(np.r_[0.0, 1.0], 0.0)
