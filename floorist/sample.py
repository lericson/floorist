"Stuff you need when sampling from floor plans"

import logging
from dataclasses import dataclass, field
from itertools import islice
from typing import Iterable, TypeAlias
from warnings import warn

import numpy as np
from scipy.spatial import distance_matrix

from . import stats
from .floorplans import FloorPlan, lines_to_path
from .polylines import (cut_segments, dedupe, distance_lines_points,
                        find_outlines, graph_to_segments, merge_nearby_points,
                        njit, path_to_polylines, project_lines_points,
                        segments_to_graph, segments_view, split_along,
                        polylines_to_path, split_segments, trim_stitch)

log = logging.getLogger(__name__)


SegmentsArray: TypeAlias = np.ndarray


@dataclass
class Extract:
    floorplan:        FloorPlan
    transparency:     bool
    clean:            bool
    walls:            SegmentsArray = field(repr=False)
    outlines:         list[SegmentsArray] = field(repr=False)
    windows_interior: SegmentsArray = field(repr=False)
    windows_exterior: SegmentsArray = field(repr=False)


def extract_segments(fplan: FloorPlan, *, cluster_points_dist, trim_min_cost,
                     transparency=True, clean=True) -> Extract:

    lines   = find_segs(fplan, kinds=set())
    walls   = find_segs(fplan, kinds={'~portal'})
    windows = find_segs(fplan, kinds={'window'})

    if clean:
        kw = dict(cluster_points_dist=cluster_points_dist, trim_min_cost=trim_min_cost)
        lines   = cleaned_segments(lines,   **kw)
        walls   = cleaned_segments(walls,   **kw)
        windows = cleaned_segments(windows, **kw)
        windows = realign_windows(windows, walls)

    outlines = [segments_view(outline) for outline in find_outlines(lines)]
    outlines_cat = np.concatenate(outlines)

    exterior = is_exterior_windows(outlines=outlines_cat, windows=windows)
    windows_ext = windows[exterior]
    windows_int = windows[~exterior]

    if transparency and 0 < windows_int.size:
        walls = cut_segments(walls, windows_int)

    walls = split_along(walls, walls)

    return Extract(fplan, transparency, clean,
                   walls, outlines, windows_int, windows_ext)


def find_segs(fplan: FloorPlan, *, kinds) -> SegmentsArray:
    return split_segments(path_to_polylines(lines_to_path(fplan.find_lines(kinds=kinds))))


@stats.measure_func
def cleaned_segments(segs, *, cluster_points_dist, trim_min_cost):

    if segs.shape[0] == 0:
        return segs.reshape(0, 2, 2)

    log.debug('input: %s, %s', segs.ptp(axis=(0, 1)), segs.mean(axis=(0, 1)))

    G = segments_to_graph(segs)
    G = merge_nearby_points(G, tol=cluster_points_dist)
    segs = graph_to_segments(G)
    log.debug('merge: %s, %s', segs.ptp(axis=(0, 1)), segs.mean(axis=(0, 1)))

    segs = dedupe(segs)
    log.debug('dedupe: %s, %s', segs.ptp(axis=(0, 1)), segs.mean(axis=(0, 1)))

    segs = split_segments(trim_stitch(segs, min_cost=trim_min_cost))
    log.debug('trim_stitch: %s, %s', segs.ptp(axis=(0, 1)), segs.mean(axis=(0, 1)))

    return segs


def realign_windows(windows, walls):
    assert windows.shape[1:] == (2, 2)
    windows_ = np.empty_like(windows)
    wall_dirs   = walls[..., 1, :] - walls[..., 0, :]
    wall_dirs  /= np.linalg.norm(wall_dirs, keepdims=True, axis=-1)
    window_dirs  = windows[..., 1, :] - windows[..., 0, :]
    window_dirs /= np.linalg.norm(window_dirs, keepdims=True, axis=-1)
    for i in range(len(windows)):
        sim = wall_dirs @ window_dirs[i]
        para = 0.9 < np.abs(sim)
        projection = project_lines_points(walls[para], windows[i])
        distances = np.linalg.norm(projection - windows[i], axis=-1)
        best_match = distances.argmin(axis=0)
        vertices_ = projection[best_match, np.arange(distances.shape[1]), :]
        window = vertices_.reshape(-1, 2, 2)
        windows_[i] = window

        # Compute error of displacement between vertex pairs. The intuition is
        # that a relaigned window should have been only translated, so the
        # window segment length should be the same before and after.
        length  = np.linalg.norm( windows[i, 0] -  windows[i, 1],  axis=-1)
        length_ = np.linalg.norm(windows_[i, 0] - windows_[i, 1], axis=-1)
        diff = length - length_
        if 5e-2 < np.abs(diff):
            warn(f'realigned windows changed length, probably bad realign: '
                 f'difference {diff:.5g} m, i={i}\n'
                 f'{windows[i]}\n'
                 f'{windows_[i]}')

    if 0:
        assert windows.shape[1:] == (2, 2)
        vertices = windows.reshape(-1, 2)
        projection = project_lines_points(walls, vertices)
        distances = np.linalg.norm(projection - vertices, axis=-1)
        best_match = distances.argmin(axis=0)
        vertices_ = projection[best_match, np.arange(distances.shape[1]), :]
        windows_ = vertices_.reshape(-1, 2, 2)

    return windows_


def is_exterior_windows(outlines: np.ndarray, windows: np.ndarray, tol: float = 1e-1) -> np.ndarray:
    outlines_segs = np.concatenate([segments_view(outline) for outline in outlines], axis=0)
    dists = distance_lines_points(outlines_segs, windows.reshape(-1, 2))
    dists = dists.reshape(outlines_segs.shape[0], *windows.shape[:-1])
    dists = dists.max(axis=-1).min(axis=0)
    return dists < tol


@njit('boolean[::1](float64[:, :, ::1], float64[:, :, ::1])')
def _old_exterior_windows(segs: np.ndarray, polylines: np.ndarray) -> np.ndarray:
    """Find which segs are exterior wrt polylines.

    Specifically, for each line segment LS in *segs*, consider the infinite
    line that is its normal. If LS's normal line intersects line segments PL in
    *polylines* on both sides of LS, then LS is not an exterior wall.
    """

    keep = np.ones(segs.shape[0], dtype=np.bool_)

    for i in range(segs.shape[0]):

        # Translate so current segment starts at a = (-x/2, -y/2) and ends at b = (x/2, y/2).
        t_i      = 0.5*(segs[i, 0] + segs[i, 1])
        x_i, y_i = 0.5*(segs[i, 1] - segs[i, 0])

        norm = np.sqrt(x_i**2 + y_i**2)
        #if norm < 1e-9:
        #    continue
        assert norm > 1e-12

        # Rotate and translate so current segment runs along the Y axis, with
        # its midpoint on the origin. The X axis is then the normal line.
        R_i = np.array([[  y_i,  x_i],
                        [ -x_i,  y_i]]) / norm

        #ls = segs[i]
        #ls_ = (ls - t_i) @ R_i

        sign_last = 0
        keep[i] = True

        for j, pl in enumerate(polylines):

            if i == j:
                continue

            pl_ = (pl - t_i) @ R_i
            #del pl

            xa_, ya_ = pl_[0]
            xb_, yb_ = pl_[1]
            #del pl_

            # PL is perpendicular to X axis, ignore
            if np.abs(ya_ - yb_) < 1e-3:
                continue

            # Compute X intersection parameter t
            t_xint = ya_ / (ya_ - yb_)

            # X axis intersection is outside PL, ignore
            if not -0.01 <= t_xint <= 1.01:
                continue

            # Compute X intercept
            x_int = xa_ + t_xint * (xb_ - xa_)

            # Ambiguous half-plane
            if np.abs(x_int) < 1e-3:
                continue

            sign = np.sign(x_int)

            if sign != sign_last and sign_last != 0:
                keep[i] = False
                break
            sign_last = sign

    return keep


def _valid_positions_gen(floorplan: FloorPlan, n: int = 100) -> Iterable[np.ndarray]:
    p0, p1 = floorplan.get_extents()

    spaces_paths = [[polylines_to_path([pl]) for pl in space.get_polylines()]
                    for space in floorplan.spaces]

    while True:
        P = np.random.uniform(p0, p1, size=(n, 2))
        inside = np.zeros(n, dtype=bool)
        for paths in spaces_paths:
            contained = np.array([path.contains_points(P) for path in paths])
            num_contained = np.count_nonzero(contained, axis=0)
            inside |= ((num_contained & 1) == 1)
        yield from P[inside]

@stats.measure_func
def sample_valid_positions(floorplan: FloorPlan, n: int) -> np.ndarray:
    gen = _valid_positions_gen(floorplan, n=n)
    poses = islice(gen, n)
    return np.array(list(poses))


@stats.measure_func
def maximum_distance_subset(points, *, n=None, min_dist=np.inf):
    n = n if n else len(points)
    dmat = distance_matrix(points, points)
    selected = np.zeros(len(points), dtype=bool)
    selected[0] = True
    while np.count_nonzero(selected) < n:
        dmin_subset = dmat[selected, :].min(axis=0)
        ind = np.argmax(dmin_subset)
        if dmin_subset[ind] < min_dist:
            break
        assert not selected[ind]
        selected[ind] = True
    return selected
