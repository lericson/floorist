"""Deduplicate line segments by expanding them to their largest overlapping
segment endpoints.

For example, if three segments are situated like this (but on top of each
other)

    --
     ---
       ----

we generate three segments

    ----
    -------
     ------

This routine is applied again until the three segments will be identical
and can be collapsed into one segment, dedupe() does this.
"""

import numpy as np

from .. import stats
from ..utils import nb_isclose
from .basic import njit, split_segments


del nb_isclose


norm_tol  = 1e-12
norm_tol2 = norm_tol**2
y_tol = 1e-4


@njit('uint32(float64[:, :, ::1], bool_[::1], float64)')
def _expand_overlapping_broadcasting(segs, where, y_tol=y_tol):

    # Unused
    where

    num_updated = 0
    segs_ = np.empty_like(segs)

    # Shorthands. Segments span a-b, where a = (x1, y1) and b = (x2, y2).
    A_, B_  = segs_[:, 0, :], segs_[:, 1, :]
    X1_, Y1_ = A_[:, 0], A_[:, 1]
    X2_, Y2_ = B_[:, 0], B_[:, 1]

    for i in range(segs.shape[0]):

        # Translate so current segment starts at a = (0, 0) and ends at b = (x, y).
        t_i      = segs[i, 0, :]
        x_i, y_i = segs[i, 1] - t_i

        norm = np.sqrt(x_i**2 + y_i**2)
        #if norm < 1e-9:
        #    continue
        assert norm_tol < norm

        # Rotate all segments so current segment ends at b' = (x', 0) where x' = |x, y|.
        R_i = np.array([[x_i, -y_i],
                        [y_i,  x_i]]) / norm

        for j in range(segs_.shape[0]):
            segs_[j] = (segs[j] - t_i) @ R_i
            #np.dot(segs_t[j], R_i, out=segs_[j])
            if X2_[j] < X1_[j]:
                A_j_tmp = A_[j].copy()
                A_[j] = B_[j]
                B_[j] = A_j_tmp

        assert np.allclose(A_[i], 0.0)
        assert np.isclose(X2_[i], norm)
        assert np.isclose(Y2_[i], 0.0)

        # Flip segments (a,b) to (b,a) s.t. x1 <= x2.
        #flip = X2_ < X1_
        #A_[flip], B_[flip] = B_[flip].copy(), A_[flip].copy()
        #assert np.all(X1_ <= X2_)

        # Segment is collinear if it's on the X axis
        collinear = (np.abs(Y1_) < y_tol) & (np.abs(Y2_) < y_tol)

        # Check if other segment's X coordinates are inside this line
        overlap_x1 = (0.0 <= X1_) & (X1_ <= X2_[i])
        overlap_x2 = (0.0 <= X2_) & (X2_ <= X2_[i])

        selected = collinear & (overlap_x1 | overlap_x2)

        x1_min = np.min(X1_[selected])
        x2_max = np.max(X2_[selected])

        # Invert and put back into original array. Overwrite all overlapping
        # line segments with the same maximum line segment, which is exactly
        # collinear with segs[i].
        update = selected & ~(np.isclose(X1_, x1_min) & np.isclose(X2_, x2_max))
        new_seg = np.array([[x1_min, 0.0],
                            [x2_max, 0.0]])
        segs[update] = (new_seg @ R_i.T) + t_i
        num_updated += np.count_nonzero(update)

    return num_updated


@njit('uint32(float64[:, :, ::1], bool_[::1], float64)')
def _expand_overlapping_segbyseg(segs, where, y_tol=y_tol):
    N = segs.shape[0]
    num_updated = 0
    eps = np.finfo(segs.dtype).eps

    for i in range(N):

        if not where[i]:
            continue

        # Translate so current segment starts at a = (0, 0) and ends at b = (x, y).
        ax_i, ay_i = segs[i, 0]
        bx_i, by_i = segs[i, 1]

        if bx_i < ax_i or (bx_i == ax_i and by_i < ay_i):
            ax_i, bx_i = bx_i, ax_i
            ay_i, by_i = by_i, ay_i

        vx = bx_i - ax_i
        vy = by_i - ay_i

        norm2 = vx**2 + vy**2

        assert norm_tol2 < norm2

        # Rotate and scale so segment i starts at (0, 0) and ends at (1, 0).
        #M = np.array([[ vx, vy],
        #              [-vy, vx]]) / norm2
        Mxx = vx/norm2
        Mxy = vy/norm2
        Myx = -Mxy
        Myy =  Mxx

        # In primed coordinate system we have
        ax_i_, ay_i_ = 0.0, 0.0
        bx_i_, by_i_ = 1.0, 0.0

        update = np.zeros(N, dtype=np.bool_)

        #print()
        #print(f'a[{i}] = ({ax_i:.2f}, {ay_i:.2f})')
        #print(f'b[{i}] = ({bx_i:.2f}, {by_i:.2f})')
        #print(f'v[{i}] = ({vx:.2f}, {vy:.2f})')

        if not 'sanity check':
            assert np.isclose((ax_i - ax_i)*Mxx + (ay_i - ay_i)*Mxy, ax_i_)
            assert np.isclose((ax_i - ax_i)*Myx + (ay_i - ay_i)*Myy, ay_i_)
            assert np.isclose((bx_i - ax_i)*Mxx + (by_i - ay_i)*Mxy, bx_i_)
            assert np.isclose((bx_i - ax_i)*Myx + (by_i - ay_i)*Myy, by_i_)

        for j in range(N):

            if not where[j]:
                continue

            ax_j, ay_j = segs[j, 0]
            bx_j, by_j = segs[j, 1]

            ax_j -= ax_i
            ay_j -= ay_i
            ax_j_ = Mxx*ax_j + Mxy*ay_j
            ay_j_ = Myx*ax_j + Myy*ay_j

            bx_j -= ax_i
            by_j -= ay_i
            bx_j_ = Mxx*bx_j + Mxy*by_j
            by_j_ = Myx*bx_j + Myy*by_j

            if bx_j_ < ax_j_ or (bx_j_ == ax_j_ and by_j_ < ay_j_):
                ax_j_, bx_j_ = bx_j_, ax_j_
                ay_j_, by_j_ = by_j_, ay_j_

            #if j == i:
            #    assert np.isclose(ax_j_, 0.0)
            #    assert np.isclose(ay_j_, 0.0)
            #    assert np.isclose(bx_j_, 1.0)
            #    assert np.isclose(by_j_, 0.0)

            # Check segments along X axis
            if y_tol < np.abs(ay_j_) or y_tol < np.abs(by_j_):
                continue

            # Check if j ends before i starts, or j ends before i starts
            if bx_i_ < ax_j_ or bx_j_ < ax_i_:
                continue

            update[j] = True

            if ax_j_ < ax_i_:
                ax_i_ = ax_j_

            if bx_i_ < bx_j_:
                bx_i_ = bx_j_

        assert ax_i_ <= 0.0
        assert 1.0 <= bx_i_

        # M is a scaling s = 1/norm and rotation R:
        #   1. M = sR
        # so
        #   2. R = M/s
        # find inverse of M with
        #   3. inv(M) = inv(sR)         sub 1 in LHS
        #   4.        = inv(s) inv(R)   scaling a matrix
        #   5.        = 1/s R^T         known identities
        #   6.        = 1/s (M/s)^T     sub 2 in 5
        #   7.        = s^-2 M^T        collect factor
        M_inv_xx =  vx
        M_inv_xy = -vy
        M_inv_yx =  vy
        M_inv_yy =  vx

        #a_ = R@(a - t)
        #a = R.T@a_ + t

        # Transform expanded segment back to original reference frame.
        ax_n  = M_inv_xx*ax_i_ + M_inv_xy*ay_i_ + ax_i
        ay_n  = M_inv_yx*ax_i_ + M_inv_yy*ay_i_ + ay_i
        bx_n  = M_inv_xx*bx_i_ + M_inv_xy*by_i_ + ax_i
        by_n  = M_inv_yx*bx_i_ + M_inv_yy*by_i_ + ay_i

        # Don't count update if line is unchanged.
        #changed = ax_i_ < 0.0 or 1.0 < bx_i_

        changed = (eps < abs(ax_i - ax_n) or
                   eps < abs(ay_i - ay_n) or
                   eps < abs(bx_i - bx_n) or
                   eps < abs(by_i - by_n))

        # All segments which have update[j] set will become the same segment.
        # There is no point in having multiple of the same segment, so we mask
        # all update[j] line segments, and then unmask update[i].
        for j in range(N):
            if update[j]:
                where[j] = False
                if changed:
                    num_updated += 1
        where[i] = True

        if changed:
            # Finally write this new line segment to the segments array.
            segs[i, 0, 0] = ax_n
            segs[i, 0, 1] = ay_n
            segs[i, 1, 0] = bx_n
            segs[i, 1, 1] = by_n

    return num_updated


def _expand_exhaustive(segs, y_tol=y_tol, expand=_expand_overlapping_segbyseg):
    n = len(segs)
    where = np.ones(n, dtype=np.bool_)
    # Routine needs to run N^2 times at worst.
    for i in range(n**2 + 1):
        num_updated = expand(segs, where, y_tol=y_tol)
        if num_updated == 0:
            return segs[where]
    raise RuntimeError('logically impossible')


def filter_null_segments(polylines):
    segs = split_segments(polylines)
    return segs[~np.all(np.isclose(segs[:, 0], segs[:, 1]), axis=1)]


@stats.measure_func
def dedupe(polylines, *, dtype=None):
    "Deduplicate segments by expanding and removing duplicate segments."
    if not len(polylines):
        return np.asarray(polylines).reshape(0, 2, 2)
    dtype = np.asarray(polylines[0]).dtype if dtype is None else dtype
    segs   = split_segments(polylines).astype(np.float64)
    norm2s = np.sum((segs[..., 1, :] - segs[..., 0, :])**2, axis=-1)
    segs   = segs[norm_tol2 < norm2s]
    try:
        segs = _expand_exhaustive(segs)
    except Exception as e:
        raise ValueError(segs) from e
    segs = np.asarray(segs, dtype=dtype)
    segs = np.unique(segs, axis=0)
    return segs


@(lambda f: f())
def _selftest():

    def array_eq(a, b):
        return a.shape == b.shape and np.all(a == b)

    inp = split_segments([[[-3.0,  0.0], [3.0, 0.0]],
                          [[ 3.0, -3.0], [3.0, 0.0]],
                          [[ 3.0,  0.0], [3.0, 3.0]]])
    ref = split_segments([[[-3.0,  0.0], [3.0, 0.0]],
                          [[ 3.0, -3.0], [3.0, 3.0]]])
    #out = _expand_exhaustive(inp, expand=_expand_overlapping_broadcasting)
    out = _expand_exhaustive(inp)
    assert array_eq(out, ref), f'out == ref\ninp:\n{inp}\nout:\n{out}\nref:\n{ref}'

    inp = np.array([[[0., 0.], [4., 0.]]]) + 1
    ref = np.array([[[0., 0.], [4., 0.]]]) + 1
    out = _expand_exhaustive(inp)
    assert array_eq(out, ref), f'out == ref\ninp:\n{inp}\nout:\n{out}\nref:\n{ref}'

    inp = np.array([[[0., 0.], [4., 0.]],
                    [[3., 0.], [0., 0.]]])
    ref = np.array([[[0., 0.], [4., 0.]]])
    out = _expand_exhaustive(inp)
    assert array_eq(out, ref), f'out == ref\ninp:\n{inp}\nout:\n{out}\nref:\n{ref}'

    inp = np.array([[[-4., -4.], [-2., -2.]],
                    [[+2., +2.], [+4., +4.]]])
    ref = np.array([[[-4., -4.], [-2., -2.]],
                    [[+2., +2.], [+4., +4.]]])
    out = _expand_exhaustive(inp)
    assert array_eq(out, ref), f'out == ref\ninp:\n{inp}\nout:\n{out}\nref:\n{ref}'

    inp = np.array([[[-4., -4.], [+4., +4.]],
                    [[-2., -2.], [-4., -4.]]])
    ref = np.array([[[-4., -4.], [+4., +4.]]])
    out = _expand_exhaustive(inp)
    assert array_eq(out, ref), f'out == ref\ninp:\n{inp}\nout:\n{out}\nref:\n{ref}'

    inp = np.array([[[-1., -1.], [+1., +1.]],
                    [[-2., -2.], [+2., +2.]],
                    [[+2., +2.], [+4., +4.]],
                    [[-2., -2.], [-4., -4.]]])
    ref = np.array([[[-4., -4.], [+4., +4.]]])
    out = _expand_exhaustive(inp)
    assert array_eq(out, ref), f'out == ref\ninp:\n{inp}\nout:\n{out}\nref:\n{ref}'


if __name__ == "__main__":

    methods = {'broadcast': _expand_overlapping_broadcasting,
               'segbyseg': _expand_overlapping_segbyseg}
    M = list(methods.keys())
    N = (10, 20, 40, 80, 160, 320, 640)
    unit_seg = np.array([[-1.0, -1.0], [1.0, 1.0]])
    lines = unit_seg[None]*np.arange(1, 1000)[:, None, None]
    lines = lines[np.random.choice(len(lines), size=len(lines), replace=False)]
    from timeit import Timer
    repeat = 10
    test = lambda n, m: _expand_exhaustive(lines[:n].copy(), expand=methods[m])
    test(N[0], M[0])
    for n in N:
        stmts = [f'test({n!r}, {m!r})' for m in M]
        globs = dict(globals(), test=test)
        timeses = []
        for stmt in stmts:
            print(f'\r\x1b[2K{stmt}', end='', flush=True)
            t = Timer(stmt, globals=globs)
            number, dt = t.autorange()
            #number = 2000
            times_list = t.repeat(repeat, number)
            times_arr = np.array(times_list) / number
            timeses.append(times_arr)
        print('\r\x1b[2K', end='')
        baseline = min(np.min(times) for times in timeses)
        for stmt, times in zip(stmts, timeses):
            mintime = np.min(times)
            print(f'{stmt:40s} speed={mintime/baseline:.2f}x time: {mintime:.3e} + {np.ptp(times):.3e}, number: {number}')
        print()
