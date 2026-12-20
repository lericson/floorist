import logging
from functools import lru_cache

import numpy as np

from ..utils import KVHeapQ
from ..polylines import njit


log = logging.getLogger(__name__)


@njit('void(float64[:], int64[:, :], float64[:, :], float64[:, :], ListType(Tuple((float64, int64, int64))))')
def _bfs_impl(qv, qij, grid, costmap, neighbors):
    h, w = costmap.shape
    assert grid.shape == costmap.shape

    heap = KVHeapQ(qv, qij)
    heap.reserve(len(neighbors)*(1 + h + w))

    #print('begin bfs')
    for it in range(h*w*(h + w)):

        #assert len(queue) < costmap.size
        if len(heap) == 0:
            break

        v, (i, j) = heap.pop()

        for dist, di, dj in neighbors:

            i_ = i + di
            j_ = j + dj

            if not ((0 <= i_ < h) and (0 <= j_ < w)):
                continue

            v_ = v + dist + costmap[i_, j_]
            if v_ < grid[i_, j_]:
                grid[i_, j_] = v_
                heap.push(v_, np.array([i_, j_]))

    else:
        #print('broken bfs', it)
        raise ValueError('bfs did not reach end')
    #print('end bfs', it)
    #print('heap capacity', heap.capacity)


@lru_cache
def _adjacency_eye(connectivity):
    return _adjacency(connectivity, np.eye(2))


def _adjacency(connectivity, metric):

    if connectivity == 4:
        neighbors = [(-1,  0),
                     (+1,  0),
                     ( 0, -1),
                     ( 0, +1)]

    elif connectivity == 8:
        neighbors = [(-1,  -1),
                     (-1,   0),
                     (-1,  +1),
                     ( 0,  -1),
                     ( 0,  +1),
                     (+1,  -1),
                     (+1,   0),
                     (+1,  +1)]

    else:
        raise ValueError(f'what is {connectivity}-connected?')

    metric = np.asarray(metric)

    # Add Euclidean cost
    neighbors = [(np.linalg.norm(metric @ (di, dj)), di, dj)
                 for di, dj in neighbors]

    # Visit lower cost first
    neighbors.sort()

    return neighbors


def bfs(*,
        costmap,
        source,
        metric,
        connectivity=8,
        dtype=np.float64):

    neighbors = _adjacency(connectivity, metric)

    # grid is a mapping (row, column) -> cost
    grid = np.full_like(costmap, np.inf, dtype=dtype)
    costmap = costmap.astype(dtype)

    i0, j0 = source
    v0 = dtype(costmap[i0, j0])
    grid[i0, j0] = v0

    from numba.typed import List
    neighbors = List(neighbors)
    qv = np.array([v0])
    qij = np.array([[i0, j0]])
    _bfs_impl(qv, qij, grid, costmap, neighbors)

    return grid


def extract_path(d, source, target, connectivity=8):
    h, w = d.shape

    source = tuple(source)
    target = tuple(target)

    # Metric is not important.
    adj = _adjacency_eye(connectivity)

    state = target

    visited = {state}
    path = [state]

    while state != source:

        i, j = state

        nbrs = [(i + di, j + dj) for _, di, dj in adj]
        nbrs = [(i_, j_) for i_, j_ in nbrs if 0 <= i_ < h and 0 <= j_ < w]
        state = min(nbrs, key=d.__getitem__)

        if np.isinf(d[state]):
            raise ValueError('no path found')

        if state in visited:
            log.warning('path contains a loop.\nsource: {source}\ntarget: {target}\npath:\n{pathstr}'.format(
                pathstr='\n'.join(map(str, path)),
                source=source,
                target=target))
            raise ValueError('path contains a loop')

        visited.add(state)
        path.append(state)

    path.reverse()
    return path


def costmap(dist_grid):
    # TODO Magic Constants
    costmap = 1e0*np.exp(4e0*(-dist_grid.clip(max=1.5)+dist_grid.min()))
    #costmap = 50*(dist_grid.max() - dist_grid)
    costmap[dist_grid <= 1] = np.inf
    return costmap
