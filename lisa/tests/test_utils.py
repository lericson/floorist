"""The key/value heap and located grids. Formerly import-time self-tests."""

import random

import numpy as np

from lisa.simulate.located_grid import LocatedGrid
from lisa.utils.kv_heapq import KVHeapQ

def test_kv_heapq_sorts():
    rng = random.Random(0)
    numbers = [int(100*rng.random()) for i in range(100)]
    qv, qij = np.empty((0,)), np.empty((0, 2), dtype=np.int64)
    h = KVHeapQ(qv, qij)
    for n in numbers:
        h.push(n, np.r_[n, n])
        for v, (i, j) in zip(h.keys[:h.length], h.vals[:h.length]):
            assert v == i == j, (v, i, j)
    sortnum = []
    while 0 < len(h):
        v, (i, j) = h.pop()
        assert v == i == j, (v, i, j)
        sortnum.append(v)
    assert sorted(numbers) == sortnum
def test_located_grid():
    lg = LocatedGrid([[0, 0], [0, 0]], scale_xy=np.r_[100, 100], origin_xy=np.r_[0.0, 0.0])
    assert np.allclose(lg.xy(np.r_[0, 0]), [-25, 25])
    assert np.allclose(lg.xy(np.r_[0.5, 0.5], compensate_subpixel=False), [-25, 25])
    assert np.allclose(lg.ij(np.r_[-25, 25]), [0.5, 0.5])
    assert np.allclose(lg.ij(np.r_[-25, 25], dtype=int), [0, 0])

