"""Polyline geometry: subdivision, trimming, turn breaking, overlap merging,
intersection splitting, outline containment and junction-free polylines.
Formerly import-time self-tests in floorist.polylines and floorist.g2."""

import numpy as np

from floorist.g2.polylines_graph import nonjunction_polylines
from floorist.polylines.basic import split_segments, subdivide_segments
from floorist.polylines.dedupe import _expand_exhaustive
from floorist.polylines.intersect import _split_intersection_impl, unique_inplace
from floorist.polylines.outline import points_inside
from floorist.polylines.trim import break_turns, trim


def array_eq(a, b):
    return a.shape == b.shape and np.all(a == b)


def test_subdivide_segments():
    segs = np.array([[[0.0, 0.0], [0.0, 9.0]]])
    assert subdivide_segments(segs, max_length=20.0)[0].tolist() == segs[0].tolist()
    assert subdivide_segments(segs, max_length=10.0)[0].tolist() == segs[0].tolist()
    assert subdivide_segments(segs, max_length=9.0)[0].tolist() == segs[0].tolist()
    assert subdivide_segments(segs, max_length=5.0)[0][:, 1].tolist() == [0.0, 4.5, 9.0]
    assert subdivide_segments(segs, max_length=8.0)[0][:, 1].tolist() == [0.0, 4.5, 9.0]


def test_trim():
    pl = x0, x1, x2, x3, x4 = np.linspace((0, 0), (1, 1), 5)
    assert np.allclose(pl_ := trim(np.asarray(pl), min_cost=1e-4), [x0, x4]), (pl, pl_)
    x2[:] = (10, -10)
    pl = x0, x1, x2, x3, x4
    assert np.allclose(pl_ := trim(np.asarray(pl)), [x0, x1, x2, x3, x4]), (pl, pl_)
    # Test what happens when we "go backwards"
    pl = x0, x1, x2, x3, x4, x0
    assert np.allclose(pl_ := trim(np.asarray(pl)), pl), (pl, pl_)


def test_trim_idempotent():
    rng = np.random.default_rng(0)
    pl = np.linspace(np.r_[0.0, 0.0], np.r_[1.0, 0.0], 100)
    pl[:, 1] += rng.normal(0.0, 1e-3, size=len(pl))
    pl = trim(pl)
    assert np.allclose(pl, trim(pl))


def test_break_turns():
    pl = x0, x1, x2, x3, x4 = np.linspace((0, 0), (4, 0), 5)
    assert np.allclose(pll_ := np.array(list(break_turns(np.asarray(pl)))), [pl]), ([pl], pll_)
    x1[1] = 10
    pll_ = list(break_turns(np.asarray(pl)))
    pll = [[x0, x1], [x1, x2], [x2, x3, x4]]
    assert len(pll_) == len(pll)
    assert all(np.allclose(pli_, pli) for pli_, pli in zip(pll_, pll)), (pll, pll_)


def test_expand_exhaustive():
    cases = [
        (split_segments([[[-3.0,  0.0], [3.0, 0.0]],
                         [[ 3.0, -3.0], [3.0, 0.0]],
                         [[ 3.0,  0.0], [3.0, 3.0]]]),
         split_segments([[[-3.0,  0.0], [3.0, 0.0]],
                         [[ 3.0, -3.0], [3.0, 3.0]]])),
        (np.array([[[0., 0.], [4., 0.]]]) + 1,
         np.array([[[0., 0.], [4., 0.]]]) + 1),
        (np.array([[[0., 0.], [4., 0.]],
                   [[3., 0.], [0., 0.]]]),
         np.array([[[0., 0.], [4., 0.]]])),
        (np.array([[[-4., -4.], [-2., -2.]],
                   [[+2., +2.], [+4., +4.]]]),
         np.array([[[-4., -4.], [-2., -2.]],
                   [[+2., +2.], [+4., +4.]]])),
        (np.array([[[-4., -4.], [+4., +4.]],
                   [[-2., -2.], [-4., -4.]]]),
         np.array([[[-4., -4.], [+4., +4.]]])),
        (np.array([[[-1., -1.], [+1., +1.]],
                   [[-2., -2.], [+2., +2.]],
                   [[+2., +2.], [+4., +4.]],
                   [[-2., -2.], [-4., -4.]]]),
         np.array([[[-4., -4.], [+4., +4.]]])),
    ]
    for inp, ref in cases:
        out = _expand_exhaustive(inp)
        assert array_eq(out, ref), f'out == ref\ninp:\n{inp}\nout:\n{out}\nref:\n{ref}'


def test_unique_inplace():
    inp = np.r_[2.0, 0.0, 1.0, 0.0, 1.0]
    ref = np.r_[0.0, 1.0, 2.0]
    out = inp.copy()
    out = out[:unique_inplace(out)]
    assert array_eq(out, ref), f'out == ref\ninp:\n{inp}\nout:\n{out}\nref:\n{ref}'


def test_split_intersection():
    inp = split_segments([[[-3.0,  0.0], [3.0, 0.0]],
                          [[ 0.0, -3.0], [0.0, 3.0]]])
    ref = split_segments([[[-3.0,  0.0], [0.0, 0.0]],
                          [[ 0.0,  0.0], [3.0, 0.0]],
                          [[ 0.0, -3.0], [0.0, 0.0]],
                          [[ 0.0,  0.0], [0.0, 3.0]]])
    out = _split_intersection_impl(inp, inp)
    assert array_eq(out, ref), f'out == ref\ninp:\n{inp}\nout:\n{out}\nref:\n{ref}'


def test_points_inside():
    box_verts = np.array([[-1.0, -1.0], [-1.0, +1.0], [+1.0, -1.0], [+1.0, +1.0]])
    box_poly = box_verts[[0, 1, 3, 2, 0]]
    points = np.array([(0.5, 0.5), (0.0, 0.0)])
    assert np.all(points_inside(points, box_poly))


def test_nonjunction_polylines():
    v00, v10, v20, v30, v40, v50 = np.linspace([0.0, 0.0], [1.0, 0.0], 6)
    v01, v11, v21, v31, v41, v51 = np.linspace([0.0, 1.0], [1.0, 1.0], 6)
    segments = np.array([[v00, v10],
                         [v10, v20],
                         [v20, v30],
                         [v30, v40],
                         [v40, v50],
                         [v10, v01],
                         [v01, v11],
                         [v11, v21],
                         [v21, v31],
                         [v31, v41],
                         ])
    list(nonjunction_polylines(segments))
