import logging

import numpy as np
from tqdm import tqdm

from config import min_point_dist
from config import max_num_points
from config import path_len_min
from config import path_len_max
from config import dist_grid_shape
from config import dist_grid_trunc_dist
from config import wall_dist_threshold
from config import interpolate_dist

from config import interpolate_max_points
from ..sample import extract_segments
from ..sample import sample_valid_positions
from ..sample import maximum_distance_subset
from ..polylines import trim_polyline
from ..polylines import polyline_length
from ..polylines import interpolate_polyline

from ..utils import execute_many
from . import bfs
from .distgrid import distance_grid
from .located_grid import LocatedGrid


f'foo {bfs}'


log = logging.getLogger(__name__)
interpolate_points = [interpolate_dist]*interpolate_max_points
assert path_len_max == interpolate_dist*interpolate_max_points


def sample_paths(floorplan):
    log.info('extracting segments')
    extract = extract_segments(floorplan, transparency=False)
    walls = np.concatenate([extract.walls, *extract.outlines])
    walls_norm = norm_segments(walls, scale_ij=dist_grid_shape)
    log.info('constructing distance grid')
    dist_grid = distance_grid(walls_norm, truncate_dist=dist_grid_trunc_dist)
    positions = sample_positions(floorplan, dist_grid)
    paths = shortest_paths(positions, dist_grid)
    paths = [interpolate_polyline(p, interpolate_points) for p in paths]
    return paths


def sample_positions(floorplan, dist_grid):
    points_xy = sample_valid_positions(floorplan, max_num_points)

    points_ij = dist_grid.ij(points_xy, dtype=np.int64)

    points_dist = dist_grid[points_ij[:, 0], points_ij[:, 1]]

    dist_subset = wall_dist_threshold < points_dist

    min_subset = maximum_distance_subset(points_xy[dist_subset],
                                         min_dist=min_point_dist)

    return points_ij[dist_subset][min_subset]


def norm_segments(segs, scale_ij):
    segs_norm = segs.copy()
    center_xy = np.mean([segs.max(axis=(0, 1)),
                         segs.min(axis=(0, 1))], axis=0)
    segs_norm -= center_xy
    scale_xy = 2.1*np.amax(np.abs(segs_norm), axis=(0, 1))
    segs_norm /= scale_xy

    return LocatedGrid(segs_norm,
                       center_xy=center_xy,
                       scale_xy=scale_xy,
                       scale_ij=scale_ij)


def shortest_paths(positions, dist_grid):

    costmap = bfs.costmap(dist_grid)

    states = [tuple(p) for p in positions]

    log.info('bfs path finding %d states', len(states))
    metric = dist_grid.xy_trans_ij
    # BFS runs in numba without the GIL, so threads parallelize it well.
    def bfs_job(state):
        return bfs.bfs(costmap=costmap, source=state, metric=metric)
    d_list = execute_many([(bfs_job, state) for state in states])
    d_mats = dict(zip(states, d_list))

    jobs = [(d_mats[source], source, target)
            for source in states
            for target in states
            if target != source]

    num_possible = len(jobs)

    paths_ij = [np.array(bfs.extract_path(d, s, t))
                for d, s, t in tqdm(jobs, leave=False)
                if not np.isinf(d[t])]

    paths_xy = [dist_grid.xy(p_ij) for p_ij in paths_ij]

    num_reachable = len(paths_ij)

    paths_xy = [trim_polyline(p) for p in paths_xy]
    paths_xy = [p for p in paths_xy if 3 < len(p)]
    paths_xy = [p for p in paths_xy if path_len_min < polyline_length(p) < path_len_max]

    log.info('%d paths collected from %d possible and %d reachable',
             len(paths_xy), num_possible, num_reachable)

    return paths_xy
