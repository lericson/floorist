import numpy as np

from .. import stats
from .basic import njit, split_segments, segments_view, sort_vertices


@stats.measure_func
def split_intersections(segs, *, dtype=None):
    "Split each segment whereever another segment crosses"
    return split_along(segs, segs, dtype=dtype)


@stats.measure_func
def split_along(segs, along, *, dtype=None):
    "Split segments in segs whereever segments in along cross"
    dtype = segs.dtype if dtype is None else dtype
    if not len(segs):
        return np.array(segs, dtype=dtype)
    segs = split_segments(segs).astype(np.float64)
    along = split_segments(along).astype(np.float64)
    out = _split_intersection_impl(segs, along)
    out = np.array(out, dtype=dtype)
    # Remove zero-length segments, happens because of integer truncation.
    out = out[~np.all(np.isclose(out[:, 0], out[:, 1]), axis=1)]
    return out


@njit('int64(float64[::1])')
def unique_inplace(arr):
    iwrite = 0
    xwrite = 0.0
    n = arr.shape[0]

    for i in range(n):

        xi = arr[i]
        imin = i
        xmin = xi

        for j in range(i + 1, n):
            xj = arr[j]
            if xj < xmin:
                imin = j
                xmin = xj

        # This condition causes deduplication
        if i == 0 or xwrite < xmin:
            xwrite = xmin
            arr[iwrite] = xmin
            iwrite += 1

        arr[imin] = xi

    return iwrite


@njit('float64[:, :, :](float64[:, :, :], float64[:, :, :])')
def _split_intersection_impl(segs, along):

    n = segs.shape[0]
    m = along.shape[0]

    # At most one cut per segment in along
    out = np.empty((n*m, 2, 2))
    out_ind = 0

    x_ints = np.empty(m + 2)

    # Iterate over each line, split at its intersections.
    for i in range(segs.shape[0]):

        # Translation s.t. current segment a = (0, 0) and ends at b = (x, y).
        ti     = segs[i, 0, :]
        xi, yi = segs[i, 1, :] - ti

        txi, tyi = ti

        norm = np.sqrt(xi**2 + yi**2)
        if norm == 0:
            continue

        # Rotation s.t. current segment ends at b' = (x', 0) where x' = |x, y|.
        Rxx =  xi / norm
        Ryx =  yi / norm
        Rxy = -Ryx
        Ryy =  Rxx

        # Current line segment is:
        x1i_ = 0.0
        x2i_ = norm

        # Number of intersections found
        num_int = 0

        x_ints[num_int] = x1i_
        num_int += 1

        for j in range(m):

            x1j = along[j, 0, 0]
            y1j = along[j, 0, 1]
            x2j = along[j, 1, 0]
            y2j = along[j, 1, 1]

            x1j_ = (x1j - txi) * Rxx + (y1j - tyi) * Ryx
            y1j_ = (x1j - txi) * Rxy + (y1j - tyi) * Ryy
            x2j_ = (x2j - txi) * Rxx + (y2j - tyi) * Ryx
            y2j_ = (x2j - txi) * Rxy + (y2j - tyi) * Ryy

            # Parallel lines cannot intersect
            if y1j_ == y2j_:
                continue

            sj = y1j_ / (y1j_ - y2j_)

            # The X intercept must lie inside segment j, i.e., 0 <= s <= 1.
            if not (0.0 <= sj <= 1.0):
                continue

            xj_int = x1j_ + sj * (x2j_ - x1j_)

            # We want to find segments j whose X intercept lies in the i'th
            # segment's _interior_. If it is on the boundary, no splitting is
            # necessary.
            if not (x1i_ < xj_int < x2i_):
                continue

            # x_ints are the X coordinates where intersections exist with segment i.
            x_ints[num_int] = xj_int
            num_int += 1

        x_ints[num_int] = x2i_
        num_int += 1

        # Important that x_ints is sorted by np.unique() here.
        #x_ints = np.unique(x_ints)
        #num_int = x_ints.shape[0]
        num_int = unique_inplace(x_ints[:num_int])

        # X coordinates must be strictly increasing. Invariant from np.unique()
        #assert np.all(x_ints[:-1] < x_ints[1:])

        for j in range(num_int):
            xj_ = x_ints[j]
            # Line has a vertex at (xj_, 0), transform back.
            xj = Rxx * xj_ + txi
            yj = Ryx * xj_ + tyi
            # Set vertex as end vertex of previous segment, if it exists.
            if 0 < j:
                out[out_ind - 1, 1, 0] = xj
                out[out_ind - 1, 1, 1] = yj
            # Set vertex as start vertex of next segment, if it exists.
            if j < num_int - 1:
                out[out_ind, 0, 0] = xj
                out[out_ind, 0, 1] = yj
                out_ind += 1

    return out[:out_ind]


@njit('float64[:, :, :](float64[:, :, :], float64[:, :, :])')
def _split_intersection_impl_list(segs, along):

    out = []
    #tol = 1e-12
    along_ = np.empty_like(along)

    # Iterate over each line, split at its intersections.
    for i in range(segs.shape[0]):

        # Translation s.t. current segment a = (0, 0) and ends at b = (x, y).
        ai       = segs[i, 0, :]
        x_i, y_i = segs[i, 1, :] - ai

        norm = np.sqrt(x_i**2 + y_i**2)
        if norm == 0:
            continue

        # Rotation s.t. current segment ends at b' = (x', 0) where x' = |x, y|.
        Rxx =  x_i/norm
        Ryx =  y_i/norm
        Rxy = -Ryx
        Ryy =  Rxx
        R = np.array([[Rxx, Rxy],
                      [Ryx, Ryy]])

        # Apply the transformation R,a
        for j in range(along_.shape[0]):
            along_[j] = (along[j] - ai) @ R

        # Shorthands. Segments span a-b, where a = (x1, y1) and b = (x2, y2).
        A_, B_  = along_[:, 0, :], along_[:, 1, :]
        X1_, Y1_ = A_[:, 0], A_[:, 1]
        X2_, Y2_ = B_[:, 0], B_[:, 1]

        # Flip segments (a,b) to (b,a) s.t. x1 <= x2.
        sort_vertices(along_)

        # Compute X intercept for all segments, i.e., where y = 0. We define the
        # segments parametrically by (x, y) = (1 - t)a + tb where 0 <= t <= 1.
        # Now we can deduce the X intercept:
        #
        #  0.      y = 0                 premise
        #  1.      x = (1-t)x1 + tx2     definition
        #  2.      y = (1-t)y1 + ty2     definition
        #  3.      y = y1 - ty1 + ty2    expand parentheses
        #  4.      y = y1 + ty2 - ty1    switch last two terms
        #  5.      y = y1 + t(y2 - y1)   factor t
        #  6.      0 = y1 + t(y2 - y1)   subst. 0 into 5
        #  7.    -y1 = t(y2 - y1)        subtract y1
        #  8.      t = -y1/(y2 - y1)     divide, switch RHS/LHS
        #  9.      t = y1/(y1 - y2)      factor negation into denom
        # 10.      x = x1 + t(x2 - x1)   analogous to 2-5
        #
        # If y1 = y2, the X intercept is undefined.
        #with np.errstate(divide='ignore', invalid='ignore'):
        T_ = Y1_/(Y1_ - Y2_)
        X_int = X1_ + T_*(X2_ - X1_)

        # Just maths.
        x1i_ = 0.0
        x2i_ = norm

        # We want to find segments j whose X intercept lies in the i'th
        # segment's _interior_. If it is on the boundary, no splitting is
        # necessary. Note that this filters out NaNs.
        overlap = (x1i_ < X_int) & (X_int < x2i_)

        # The X intercept must lie inside the segment j, i.e., 0 <= t <= 1.
        inside  = (0.0 <= T_) & (T_ <= 1.0)

        # X_out are the X coordinates where intersections exist with segment i.
        X_out = np.concatenate((np.array([x1i_]), X_int[overlap & inside], np.array([x2i_])))

        # Important that X_out is sorted by np.unique() here.
        X_out = np.unique(X_out)

        # X coordinates must be strictly increasing. Invariant from np.unique()
        #assert np.all(X_out[:-1] < X_out[1:])

        # Create segments from pairs of X_out coordinates, let their y = 0.
        num_int = X_out.shape[0]
        verts_out = np.empty((num_int, 2))
        num_out = 0
        for j in range(num_int):
            # Skip intersections at nearly same place
            #if 0 < j and X_out[j] - X_out[j-1] < tol:
            #    continue
            verts_out[num_out, :] = np.array([X_out[j], 0.0]) @ R.T + ai
            num_out += 1

        out.extend(segments_view(verts_out[:num_out]))

    out_arr = np.empty((len(out), 2, 2))
    for j in range(out_arr.shape[0]):
        out_arr[j] = out[j]
    return out_arr


@(lambda f: f())
def _selftest():
    def array_eq(a, b):
        return a.shape == b.shape and np.all(a == b)

    inp = np.r_[2.0, 0.0, 1.0, 0.0, 1.0]
    ref = np.r_[0.0, 1.0, 2.0]
    out = inp.copy()
    out = out[:unique_inplace(out)]
    assert array_eq(out, ref), f'out == ref\ninp:\n{inp}\nout:\n{out}\nref:\n{ref}'

    inp = split_segments([[[-3.0,  0.0], [3.0, 0.0]],
                          [[ 0.0, -3.0], [0.0, 3.0]]])
    ref = split_segments([[[-3.0,  0.0], [0.0, 0.0]],
                          [[ 0.0,  0.0], [3.0, 0.0]],
                          [[ 0.0, -3.0], [0.0, 0.0]],
                          [[ 0.0,  0.0], [0.0, 3.0]]])
    #out = _expand_exhaustive(inp, expand=_expand_overlapping_broadcasting)
    out = _split_intersection_impl(inp, inp)
    assert array_eq(out, ref), f'out == ref\ninp:\n{inp}\nout:\n{out}\nref:\n{ref}'



if __name__ == "__main__":

    methods = {'impl': _split_intersection_impl,
               'list': _split_intersection_impl_list}
    M = list(methods.keys())
    N = (10, 20, 40, 80, 160, 320, 640)
    lines = np.random.uniform(-1, 1, size=(max(N), 2, 2))
    from timeit import Timer
    repeat = 10
    test = lambda n, m: methods[m](lines[:n].copy(), lines[:n])
    for m in M:
        test(N[0], m)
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
