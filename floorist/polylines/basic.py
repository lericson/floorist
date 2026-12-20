import collections
from functools import wraps
from typing import Sequence, Iterable, Any, Protocol, TypeAlias, TypeVar, runtime_checkable

import numba as nb
import numpy as np
from numpy import typing as npt
from numpy.lib.stride_tricks import as_strided

from .. import stats

T = TypeVar('T', int, float)
Pos: TypeAlias = tuple[T, T]
PolyLine: TypeAlias = Sequence[Pos]
# A single polyline as an array
PolyLineArray: TypeAlias = np.ndarray
LineSegment: TypeAlias = tuple[Pos, Pos]
# Many 2-vertex polylines
LineSegmentArray: TypeAlias = np.ndarray


@runtime_checkable
class MPLPathLike(Protocol):
    MOVETO:   Any
    LINETO:   Any
    codes:    npt.ArrayLike | None
    vertices: npt.ArrayLike
    def __init__(self, vertices, codes=None, closed=False, readonly=False): ...
    def contains_points(self, points, transform=None, radius=0.0): ...


def compose(f):
    def composer(g):
        @wraps(g)
        def inner(*a, **k):
            return f(g(*a, **k))
        return inner
    return composer


def njit(*a, **kw):
    kw.setdefault('cache', True)
    kw.setdefault('nogil', True)
    kw.setdefault('nopython', True)
    kw.setdefault('parallel', False)
    return nb.jit(*a, **kw)


class PathBuilder:
    path_cls: type[MPLPathLike]

    def __init__(self, vertices=None, codes=None, path_cls=None):
        self.vertices = list(vertices) if vertices else []
        self.codes    = list(codes)    if codes    else []
        if path_cls is None:
            from matplotlib.path import Path as MPLPath
            path_cls = MPLPath
        self.path_cls = path_cls

    def move_to(self, vertex):
        self.vertices.append(vertex)
        self.codes.append(self.path_cls.MOVETO)

    def line_to(self, vertex):
        self.vertices.append(vertex)
        self.codes.append(self.path_cls.LINETO)

    def is_cursor_at(self, vertex):
        return bool(self) and np.allclose(self.last_vertex, vertex)

    def __len__(self):
        return len(self.vertices)

    def __bool__(self):
        return 0 < len(self)

    @property
    def last_vertex(self):
        return self.vertices[-1]

    def to_path(self) -> MPLPathLike:
        if not bool(self):
            return self.path_cls(np.empty((0, 2)), np.empty((0,)))
        return self.path_cls(self.vertices, self.codes)

    @classmethod
    def start_at(cls, vert):
        self = cls()
        self.move_to(vert)
        return self


def find_center_scale(vertices):
    vert_min = vertices.min(axis=0)
    vert_max = vertices.max(axis=0)
    center = 0.5 * (vert_min + vert_max)
    aabb = vert_max - vert_min
    scale = np.max(np.abs(aabb))
    return center, scale


def normalize_vertices(vertices):
    center, scale = find_center_scale(vertices)
    return (vertices - center) / scale


def plot_path(path: MPLPathLike | Sequence[PolyLine | PolyLineArray] | LineSegmentArray, *,
              autoscale=True, ax=None, fig=None, text=False, vert_size=2,
              label=None, text_x=0.02, text_y=0.98, text_va='top', shift=0.0,
              color=None, zorder=1, **kw):

    from matplotlib import patches as mpatches
    from matplotlib import patheffects as mpe
    from matplotlib import pyplot as plt
    from matplotlib.path import Path as MPLPath

    code_names = {MPLPath.MOVETO: 'M',
                  MPLPath.LINETO: 'L'}

    def _label_for_path(path, *, label):
        counts = collections.Counter(path.codes)
        parts = [f'{counts.pop(code, 0)}{name}' for code, name in code_names.items()]
        if counts:
            parts.append(f'?i{sum(counts.values())}')
        lines = [label,
                 f'{len(path.vertices)} vertices',
                 ' '.join(parts)]
        return '\n'.join(filter(None, lines))

    if not isinstance(path, MPLPathLike):
        path = polylines_to_path(path)

    fig = plt.gcf() if fig is None else fig
    ax  = fig.gca() if ax is None else ax

    color = ax._get_patches_for_fill.get_next_color() if color is None else color

    kw.setdefault('facecolor', 'None')

    codes = np.asarray(path.codes)
    verts = np.asarray(path.vertices)
    path = MPLPath(verts + shift, codes)
    patch = mpatches.PathPatch(path, edgecolor=color, zorder=zorder, **kw)
    ax.add_patch(patch)

    if 0 < vert_size:
        ax.scatter(verts[:, 0], verts[:, 1], s=vert_size,
                   color=color, label=label, **kw)

    if autoscale:
        ax.autoscale()

    if text:
        s = _label_for_path(path, label=label)
        t = ax.text(text_x, text_y, s, transform=ax.transAxes,
                    va=text_va, color=color, alpha=kw.get('alpha'),
                    zorder=zorder+1e3)
        shadow = mpe.withSimplePatchShadow(offset=(1, -1),
                                           alpha=0.8*kw.get('alpha', 1.0))
        t.set_path_effects([shadow])

    return patch


def plot_paths(paths, fig_size=(4.0, 4/3), n_cols=3, **kw):
    from matplotlib import pyplot as plt
    paths = list(paths)
    n_plot = len(paths)
    n_cols = np.minimum(n_plot, n_cols)
    n_rows = int(np.ceil(n_plot / n_cols))
    paths += [None] * (n_cols * n_rows - n_plot)
    fig, axs = plt.subplots(n_rows, n_cols, sharex='all', sharey='all', squeeze=False,
                            subplot_kw=dict(adjustable='box', aspect='equal'),
                            figsize=fig_size*np.r_[n_cols, n_rows])
    for i, path in enumerate(paths):
        row, col = np.divmod(i, n_cols)
        ax = axs[row, col]
        if path is not None:
            plot_path(path, ax=ax, fig=fig, **kw)
        else:
            axs[row, col].text(0.5, 0.5, 'N/A', transform=ax.transAxes,
                               va='center', ha='center')
    fig.subplots_adjust(left=0., right=1., bottom=0., top=1., wspace=0.025, hspace=0.025)


def path_to_polylines(path: MPLPathLike) -> list[PolyLineArray]:

    codes = np.asarray(path.codes)
    verts = np.asarray(path.vertices)
    polylines: list[list[PolyLineArray]] = []

    for code, vert in zip(codes, verts):
        if code == path.MOVETO:
            polylines.append([])
        elif code == path.LINETO:
            prev_vert = polylines[-1][-1]
            # Some segments may have quantized to zero length.
            if np.allclose(vert, prev_vert):
                continue
        else:
            0/0

        polylines[-1].append(vert)

    return [np.array(line) for line in polylines]


def polylines_to_path(polylines: Iterable[PolyLine | PolyLineArray] | LineSegmentArray) -> MPLPathLike:
    "Polylines into a Path"
    from matplotlib.path import Path as MPLPath
    codes = []
    verts: list[Any] = []
    for line in polylines:
        codes.append(MPLPath.MOVETO)
        codes.extend([MPLPath.LINETO] * (len(line) - 1))
        verts.extend(line)
    return MPLPath(np.array(verts).reshape(-1, 2), codes)


def polyline_length(pl: PolyLine):
    return np.sum(np.linalg.norm(np.diff(pl, axis=0), axis=-1))


@compose(np.asarray)
def split_segments(polylines: Sequence[PolyLine]) -> list[PolyLine]:
    "Split set of polylines into set of constituent line segments"
    return [[a, b] for line in polylines for a, b in zip(line[:-1], line[1:])]


@njit
def offset_segments(segs, offset):
    "Remove *offset* units of length from endpoints of each segment"
    a = segs[..., 0, :]
    b = segs[..., 1, :]
    dr  = (b-a)/2.0
    mid = (b+a)/2.0
    #norm = np.linalg.norm(dr, axis=-1, keepdims=True)
    norm = np.sqrt((dr**2).sum(axis=-1))
    # Force zero norms to one, dr will be zero anyway
    norm[norm == 0.0] = 1.0
    norm = np.expand_dims(norm, axis=-1)
    a_ = mid - dr*(1 - offset/norm)
    b_ = mid + dr*(1 - offset/norm)
    return np.stack((a_, b_), axis=-2)


def extend_segments(segs, length):
    "Lengthen segments *segs* by *length* on either side."
    return offset_segments(segs, -length)


@njit
def segments_view(poly):
    num_verts, num_coords = poly.shape
    stride_vert, stride_coord = poly.strides
    segs_shape   = (num_verts-1, 2, num_coords)
    segs_strides = (stride_vert, stride_vert, stride_coord)
    return as_strided(poly, shape=segs_shape, strides=segs_strides)


def interpolate_polyline(line, dt, *, error_on_outside=False,
                         include_start=True, return_subset=True):
    """
    Find interpolation point line(t) for each t in times, with the line
    parameterized between 0 and the arc length of line().
    """

    times = np.cumsum(dt)
    time_it = iter(times)
    points_it = iter(line)

    start, stop = None, next(points_it)
    arclen = 0.0

    t_start = 0.0
    t = next(time_it, None)

    line_out = []
    interp_indices = []

    if include_start and 0 < len(line):
        # First point will always be the polyline's first point,
        # so add index zero unless line is empty.
        interp_indices.append(0)

    while t is not None:
        t_rel = (t - t_start) / arclen if 0 < arclen else np.nan

        if 0.0 <= t_rel < 1.0:
            line_out.append((1.0 - t_rel)*start + t_rel*stop)
            interp_indices.append(len(line_out)-1)
            t = next(time_it, None)

        else:
            t_start += arclen
            start, stop = stop, next(points_it, None)
            line_out.append(start)

            if stop is None:
                if error_on_outside:
                    raise ValueError('interpolation point outside polyline')
                break

            arclen = np.linalg.norm(stop - start)

    line_out = np.array(line_out)
    interp_indices = np.array(interp_indices)
    if return_subset:
        return line_out[interp_indices]
    else:
        return line_out, interp_indices


@stats.measure_func
@compose(list)
def subdivide_segments(polylines: Sequence[PolyLine], *, max_length: float,
                       eps=np.finfo(float).eps) -> Iterable[PolyLineArray]:
    for a, b in split_segments(polylines):
        d = np.linalg.norm(b - a)
        # When n = 2, linspace returns [a,          b].
        # When n = 3, linspace returns [a, (a+b)/2, b].
        n = max(2, int(d / max_length - eps) + 2)
        yield np.linspace(a, b, n, dtype=a.dtype)

segs = np.array([[[0.0, 0.0], [0.0, 9.0]]])
assert subdivide_segments(segs, max_length=20.0)[0].tolist() == segs[0].tolist()
assert subdivide_segments(segs, max_length=10.0)[0].tolist() == segs[0].tolist()
assert subdivide_segments(segs, max_length=9.0)[0].tolist() == segs[0].tolist()
assert subdivide_segments(segs, max_length=5.0)[0][:, 1].tolist() == [0.0, 4.5, 9.0]
assert subdivide_segments(segs, max_length=8.0)[0][:, 1].tolist() == [0.0, 4.5, 9.0]
del segs


def unit_grid(n):
    xs = np.linspace(-1, 1, n, endpoint=True)
    ys = np.array([-1, 1])
    xs = as_strided(xs, shape=(n, 2), strides=(*xs.strides, 0), writeable=False)
    ys = as_strided(ys, shape=(n, 2), strides=(0, *ys.strides), writeable=False)
    grid = np.concatenate((np.stack((xs, ys), axis=-1),
                           np.stack((ys, xs), axis=-1)),
                          axis=0)
    return grid


@njit('Tuple([float64[:, :], float64[:]])(float64[:], float64[:], float64[:, :], b1)')
def project_points_line(x0, x1, P, clip=True):
    """Project points P onto line segment x0-x1

    Each point p in P is projected to a point p' which is the nearest point on
    the line segment. The line segment is parameterized by LS(t) such that
    LS(0) = x0, LS(1) = x1. The points p' in P' and their corresponding
    parameters T are returned.
    """
    v = x1 - x0
    T_ = np.dot(P - x0, v)/np.dot(v, v)
    if clip:
        T_[T_ < 0.0] = 0.0
        T_[1.0 < T_] = 1.0
    P_  = np.expand_dims(T_, -1) * np.expand_dims(v, 0)
    P_ += x0
    return P_, T_


@njit('float64[:, :, :](float64[:, :, :], float64[:, :])')
def project_lines_points(lines, points):
    n_points, n_dims = points.shape
    n_lines = lines.shape[0]
    assert lines.shape == (n_lines, 2, n_dims)
    out = np.empty((n_lines, n_points, n_dims))
    for i in range(n_lines):
        a, b = lines[i]
        out[i], _ = project_points_line(a, b, points, clip=True)
    return out


def distance_lines_points(lines, points):
    points_ = project_lines_points(lines, points)
    return np.linalg.norm(points_ - points, axis=-1)


@njit
def sort_vertices(segs, copy=False):
    assert segs.shape[-2] == 2
    if copy:
        segs = segs.copy()
    A_, B_  = segs[..., 0, :], segs[..., 1, :]
    X1_, Y1_ = A_[:, 0], A_[:, 1]
    X2_, Y2_ = B_[:, 0], B_[:, 1]

    # Flip segments (a,b) to (b,a) s.t. x1 <= x2.
    flip = (X2_ < X1_) | ((X2_ == X1_) & (Y2_ < Y1_))
    A_[flip], B_[flip] = B_[flip].copy(), A_[flip].copy()
    if copy:
        return segs


@njit
def rowwise_difference(haystack, needles):
    "Remove rows from haystack that are close to one the rows in needles"
    out = np.empty_like(haystack)
    n = 0
    for i in range(haystack.shape[0]):
        for j in range(needles.shape[0]):
            if np.allclose(haystack[i], needles[j]):
                break
        else:
            out[n] = haystack[i]
            n += 1
    return out[:n]


@stats.measure_func
def sorted_segments(segs: npt.ArrayLike, p: Pos) -> tuple[PolyLineArray, np.ndarray, np.ndarray]:
    "Sort segments in order of increasing distance from the given point"
    segs   = np.asarray(segs)
    segsf  = np.array(segs, dtype=np.float64)
    point  = np.array(p, dtype=np.float64)
    points = project_lines_points(segsf, point[None])[:, 0, :]
    dists  = np.linalg.norm(points - p, axis=1)
    inds   = np.argsort(dists)
    return segs[inds], points[inds], dists[inds]
