import numpy as np
from typing import Any, Iterable

from .basic import PolyLineArray, njit


_NumberTypes = 'float64', 'float32'


@njit([f'{NumT}({NumT}[:, :])' for NumT in _NumberTypes])
def _triplet_area(triplet: np.ndarray) -> float:
    (x0, y0), (x1, y1), (x2, y2) = triplet
    signed_area_2x = x0*y1 - x0*y2 - x1*y0 + x1*y2 + x2*y0 - x2*y1
    return 0.5*np.abs(signed_area_2x)


@njit([f'{NumT}({NumT}[:, :])' for NumT in _NumberTypes])
def _cos_sim(triplet: np.ndarray) -> float:
    a, b, c = triplet
    ab = b - a
    ac = c - a
    abacnorm = np.sqrt(np.dot(ab, ab) * np.dot(ac, ac))
    if abacnorm == 0.0:
        return 1.0
    abac = np.dot(ab, ac)
    return abac/abacnorm


@njit([f'{NumT}({NumT}[:, :])' for NumT in _NumberTypes])
def _projection_distance(triplet: np.ndarray) -> float | np.floating:
    """For a triplet of points A, B, C, let B' be the projection of B onto AC
    and clip B' to lie inside AC. Return the distance."""

    a, b, c = triplet
    v = c - a
    vv = np.dot(v, v)
    if vv == 0.0:
        return 0.0
    t = np.dot(b - a, v) / vv
    if t < 0.0:
        t = 0.0
    elif 1.0 < t:
        t = 1.0
    #delta = np.expand_dims(t, -1) * np.expand_dims(v, 0)
    delta = a + t*v - b
    #       ^^^^^^^ B'
    return np.linalg.norm(delta)



# Don't typespec because it's impossible to do right with default arguments.
@njit
def trim_indices(line: PolyLineArray, min_cost=1e-4) -> np.ndarray:
    """Trim line segments from a polyline"""

    n = len(line)
    inds = np.arange(n)
    cost = np.empty(n)

    # Never remove first or last segments.
    cost[0] = cost[-1] = np.inf
    for i in range(1, n - 1):
        cost[i] = _projection_distance(line[inds[i-1:i+2]])

    # m is the number of remaining vertices.
    for m in range(n, 1, -1):

        selected = np.argmin(cost).item()
        if min_cost < cost[selected]:
            break

        # Erase the selected vertex.
        inds[selected:-1] = inds[selected+1:]
        cost[selected:-1] = cost[selected+1:]

        # Recompute the 3 costs that contained the now erased vertex.
        for i in range(max(1, selected - 1), min(selected + 2, m - 2)):
            #cost[i] = _triplet_area(line[inds[i-1:i+2]])
            cost[i] = _projection_distance(line[inds[i-1:i+2]])

    return inds[:m]


def trim(line: PolyLineArray, min_cost=1e-4) -> PolyLineArray:
    indices = trim_indices(line, min_cost=min_cost)
    return line[indices]


@(lambda f: f())
def _selftest():
    pl = x0, x1, x2, x3, x4 = np.linspace((0, 0), (1, 1), 5)
    assert np.allclose(pl_ := trim(np.asarray(pl), min_cost=1e-4), [x0, x4]), (pl, pl_)
    x2[:] = (10, -10)
    pl = x0, x1, x2, x3, x4
    assert np.allclose(pl_ := trim(np.asarray(pl)), [x0, x1, x2, x3, x4]), (pl, pl_)
    # Test what happens when we "go backwards"
    pl = x0, x1, x2, x3, x4, x0
    assert np.allclose(pl_ := trim(np.asarray(pl)), pl), (pl, pl_)


@(lambda f: f())
def _selftest2():
    pl = np.linspace(np.r_[0.0, 0.0], np.r_[1.0, 0.0], 100)
    pl[:, 1] += np.random.normal(0.0, 1e-3, size=len(pl))
    pl = trim(pl)
    assert np.allclose(pl, trim(pl))


def break_turns(line: PolyLineArray, min_cost=1e-4):
    "Break a polyline into multiple polylines whereever it turns"
    start = 0
    #cos_angle = np.cos(angle)
    for i in range(2, len(line)):
        #if _cos_sim(line[i-2:i+1]) < cos_angle:
        if min_cost < _projection_distance(line[i-2:i+1]):
            end = i
            yield line[start:end]
            start = end-1
    yield line[start:]


pl: Any
pll: Any
pll_: Any
pl = x0, x1, x2, x3, x4 = np.linspace((0, 0), (4, 0), 5)
pll_ = np.array(list(break_turns(np.asarray(pl))))
assert np.allclose(pll_ := np.array(list(break_turns(np.asarray(pl)))), [pl]), ([pl], pll_)
x1[1] = 10
pll_ = list(break_turns(np.asarray(pl)))
pll = [[x0, x1], [x1, x2], [x2, x3, x4]]
assert all(np.allclose(pli_, pli) for pli_, pli in zip(pll_, pll)), (pll, pll_)
del pl, pll, pll_, x0, x1, x2, x3, x4


def stitch(polylines: Iterable[PolyLineArray]) -> list[PolyLineArray]:
    "Stitch together polylines that end where the previous started"
    out: list[list[np.ndarray]] = []
    for line in polylines:
        if not (out and np.allclose(line[0], out[-1][-1])):
            out.append([])
        out[-1].extend(line)
    return [np.array(line) for line in out]


def trim_stitch(polylines: Iterable[PolyLineArray], *, min_cost=1e-4) -> list[PolyLineArray]:
    return [trim(line, min_cost=min_cost)
            for line in stitch(polylines)
            for subline in break_turns(line, min_cost=min_cost)]


# Old names
trim_polyline = trim
stitch_segments = stitch
remove_segments = trim_stitch
