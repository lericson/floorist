import logging
from functools import lru_cache

import numpy as np

from ..polylines import njit


log = logging.getLogger(__name__)


# The heap below is the same algorithm as utils.KVHeapQ (so items pop in the
# same order) but keeps keys and (i, j) in flat arrays, avoiding an array
# allocation per push and pop.

@njit(inline='always')
def _heap_siftdown(keys, I, J, startpos, pos):
    new_key, new_i, new_j = keys[pos], I[pos], J[pos]
    while pos > startpos:
        parentpos = (pos - 1) >> 1
        if new_key < keys[parentpos]:
            keys[pos], I[pos], J[pos] = keys[parentpos], I[parentpos], J[parentpos]
            pos = parentpos
            continue
        break
    keys[pos], I[pos], J[pos] = new_key, new_i, new_j


@njit(inline='always')
def _heap_siftup(keys, I, J, length, pos):
    startpos = pos
    new_key, new_i, new_j = keys[pos], I[pos], J[pos]
    childpos = 2*pos + 1
    while childpos < length:
        rightpos = childpos + 1
        if rightpos < length and not keys[childpos] < keys[rightpos]:
            childpos = rightpos
        keys[pos], I[pos], J[pos] = keys[childpos], I[childpos], J[childpos]
        pos = childpos
        childpos = 2*pos + 1
    keys[pos], I[pos], J[pos] = new_key, new_i, new_j
    _heap_siftdown(keys, I, J, startpos, pos)


@njit
def _grow(arr, capacity):
    new = np.empty(capacity, dtype=arr.dtype)
    new[:len(arr)] = arr
    return new


@njit('void(float64, int64, int64, float64[:, :], float64[:, :], ListType(Tuple((float64, int64, int64))))')
def _bfs_impl(v0, i0, j0, grid, costmap, neighbors):
    h, w = costmap.shape
    assert grid.shape == costmap.shape

    capacity = len(neighbors)*(1 + h + w) + 1
    keys = np.empty(capacity)
    I = np.empty(capacity, dtype=np.int64)
    J = np.empty(capacity, dtype=np.int64)
    keys[0], I[0], J[0] = v0, i0, j0
    length = 1

    #print('begin bfs')
    for it in range(h*w*(h + w)):

        #assert len(queue) < costmap.size
        if length == 0:
            break

        # Pop smallest item
        length -= 1
        v, i, j = keys[0], I[0], J[0]
        if 0 < length:
            keys[0], I[0], J[0] = keys[length], I[length], J[length]
            _heap_siftup(keys, I, J, length, 0)

        for dist, di, dj in neighbors:

            i_ = i + di
            j_ = j + dj

            if not ((0 <= i_ < h) and (0 <= j_ < w)):
                continue

            v_ = v + dist + costmap[i_, j_]
            if v_ < grid[i_, j_]:
                grid[i_, j_] = v_
                if capacity <= length:
                    capacity = 7 + 2*capacity
                    keys = _grow(keys, capacity)
                    I = _grow(I, capacity)
                    J = _grow(J, capacity)
                keys[length], I[length], J[length] = v_, i_, j_
                length += 1
                _heap_siftdown(keys, I, J, 0, length - 1)

    else:
        #print('broken bfs', it)
        raise ValueError('bfs did not reach end')
    #print('end bfs', it)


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
    _bfs_impl(v0, i0, j0, grid, costmap, neighbors)

    return grid


@njit
def _extract_path_impl(d, si, sj, ti, tj, adj):
    "Descend d from target to source. Returns (path, status), status 0 is ok."
    h, w = d.shape
    path = [(ti, tj)]
    visited = {ti*w + tj}
    i, j = ti, tj
    while (i, j) != (si, sj):
        # Same as min(nbrs, key=d.__getitem__): first neighbor with least d.
        best_i = best_j = -1
        for di, dj in adj:
            i_, j_ = i + di, j + dj
            if not (0 <= i_ < h and 0 <= j_ < w):
                continue
            if best_i < 0 or d[i_, j_] < d[best_i, best_j]:
                best_i, best_j = i_, j_
        i, j = best_i, best_j
        if np.isinf(d[i, j]):
            return path, 1
        if i*w + j in visited:
            return path, 2
        visited.add(i*w + j)
        path.append((i, j))
    return path, 0


def extract_path(d, source, target, connectivity=8):

    source = tuple(source)
    target = tuple(target)

    # Metric is not important.
    adj = np.array([(di, dj) for _, di, dj in _adjacency_eye(connectivity)], dtype=np.int64)

    path, status = _extract_path_impl(d, *source, *target, adj)

    if status == 1:
        raise ValueError('no path found')

    if status == 2:
        log.warning('path contains a loop.\nsource: {source}\ntarget: {target}\npath:\n{pathstr}'.format(
            pathstr='\n'.join(map(str, path)),
            source=source,
            target=target))
        raise ValueError('path contains a loop')

    return np.array(path[::-1], dtype=np.int64).reshape(-1, 2)


@njit
def _logaddexp(a, b):
    if a == -np.inf:
        return b
    if b == -np.inf:
        return a
    m = max(a, b)
    return m + np.log1p(np.exp(-abs(a - b)))


@njit
def _is_pred(d, costmap, i, j, i_, j_, dist, rtol):
    "Is (i_, j_) a predecessor of (i, j) on some shortest path?"
    return abs(d[i_, j_] + dist + costmap[i, j] - d[i, j]) <= rtol*d[i, j]


@njit
def _path_log_counts_impl(d, costmap, adj, dists, rtol):
    h, w = d.shape
    logn = np.full((h, w), -np.inf)
    order = np.argsort(d.ravel())
    # The source has the least cost, and predecessors always come earlier.
    i0, j0 = order[0] // w, order[0] % w
    logn[i0, j0] = 0.0
    for k in range(1, order.shape[0]):
        i, j = order[k] // w, order[k] % w
        if np.isinf(d[i, j]):
            break
        acc = -np.inf
        for n in range(adj.shape[0]):
            i_, j_ = i + adj[n, 0], j + adj[n, 1]
            if not (0 <= i_ < h and 0 <= j_ < w):
                continue
            if _is_pred(d, costmap, i, j, i_, j_, dists[n], rtol):
                acc = _logaddexp(acc, logn[i_, j_])
        logn[i, j] = acc
    return logn


@njit
def _sample_path_impl(d, costmap, logn, si, sj, ti, tj, adj, dists, rtol, seed):
    "Walk back from target, picking each predecessor by its share of shortest paths."
    np.random.seed(seed)
    h, w = d.shape
    path = [(ti, tj)]
    i, j = ti, tj
    while (i, j) != (si, sj):
        r = np.random.random()
        best_i = best_j = -1
        cum = 0.0
        for n in range(adj.shape[0]):
            i_, j_ = i + adj[n, 0], j + adj[n, 1]
            if not (0 <= i_ < h and 0 <= j_ < w):
                continue
            if not _is_pred(d, costmap, i, j, i_, j_, dists[n], rtol):
                continue
            best_i, best_j = i_, j_
            cum += np.exp(logn[i_, j_] - logn[i, j])
            if r < cum:
                break
        if best_i < 0:
            return path, 1
        i, j = best_i, best_j
        path.append((i, j))
    return path, 0


def _adjacency_arrays(connectivity, metric):
    neighbors = _adjacency(connectivity, metric)
    dists = np.array([dist for dist, _, _ in neighbors])
    adj = np.array([(di, dj) for _, di, dj in neighbors], dtype=np.int64)
    return adj, dists


def path_log_counts(d, *, costmap, metric, connectivity=8, rtol=1e-9):
    """Natural log of the number of shortest paths from the source of *d* to
    each cell. Costs within *rtol* count as equal."""
    adj, dists = _adjacency_arrays(connectivity, metric)
    return _path_log_counts_impl(d, costmap.astype(d.dtype), adj, dists, rtol)


def sample_path(d, logn, source, target, *, costmap, metric, seed, connectivity=8, rtol=1e-9):
    """Sample a shortest path uniformly at random, given *logn* from
    path_log_counts. Same output format as extract_path."""
    adj, dists = _adjacency_arrays(connectivity, metric)
    path, status = _sample_path_impl(d, costmap.astype(d.dtype), logn,
                                     *source, *target, adj, dists, rtol, seed)
    if status != 0:
        raise ValueError(f'no shortest path from {source} to {target}')
    return np.array(path[::-1], dtype=np.int64).reshape(-1, 2)


def path_cost(path, *, costmap, metric):
    "Cost of *path* as the BFS counts it, starting with the source cell's cost."
    steps = np.diff(path, axis=0)
    return (costmap[tuple(path[0])] +
            np.linalg.norm(steps @ np.asarray(metric).T, axis=-1).sum() +
            costmap[path[1:, 0], path[1:, 1]].sum())


def costmap(dist_grid):
    # TODO Magic Constants
    costmap = 1e0*np.exp(4e0*(-dist_grid.clip(max=1.5)+dist_grid.min()))
    #costmap = 50*(dist_grid.max() - dist_grid)
    costmap[dist_grid <= 1] = np.inf
    return costmap
