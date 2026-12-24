import logging
import random

import numpy as np
from tqdm import tqdm

from lisa.config import SamplerConfig
from lisa.floorplans.sample import extract_segments
from lisa.floorplans.sample import sample_valid_positions
from lisa.floorplans.sample import maximum_distance_subset
from polylines import trim_polyline
from polylines import polyline_length
from polylines import interpolate_polyline

from lisa.utils import execute_many
from lisa.simulate import bfs
from lisa.simulate.distgrid import distance_grid
from lisa.simulate.located_grid import LocatedGrid


f'foo {bfs}'


log = logging.getLogger(__name__)


def sample_paths(floorplan, cfg: SamplerConfig):
    log.info('extracting segments')
    extract = extract_segments(floorplan, transparency=False,
                               cluster_points_dist=cfg.cluster_points_dist,
                               trim_min_cost=cfg.trim_min_cost,
                               outline_follow_graph=cfg.outline_follow_graph)
    walls = np.concatenate([extract.walls, *extract.outlines])
    walls_norm = norm_segments(walls, scale_ij=cfg.dist_grid_shape)
    log.info('constructing distance grid')
    dist_grid = distance_grid(walls_norm, truncate_dist=cfg.dist_grid_trunc_dist)
    positions = sample_positions(floorplan, dist_grid, cfg)
    paths = shortest_paths(positions, dist_grid, cfg)
    interpolate_points = [cfg.interpolate_dist]*cfg.interpolate_max_points
    paths = [interpolate_polyline(p, interpolate_points) for p in paths]
    return paths


def sample_positions(floorplan, dist_grid, cfg: SamplerConfig):
    points_xy = sample_valid_positions(floorplan, cfg.max_num_points)

    points_ij = dist_grid.ij(points_xy, dtype=np.int64)

    points_dist = dist_grid[points_ij[:, 0], points_ij[:, 1]]

    dist_subset = cfg.wall_dist_threshold < points_dist

    min_subset = maximum_distance_subset(points_xy[dist_subset],
                                         min_dist=cfg.min_point_dist)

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


def shortest_paths(positions, dist_grid, cfg: SamplerConfig):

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

    if cfg.path_choice == 'first':
        paths_ij = [np.array(bfs.extract_path(d, s, t))
                    for d, s, t in tqdm(jobs, leave=False)
                    if not np.isinf(d[t])]

    elif cfg.path_choice == 'sample':
        def counts_job(state):
            return bfs.path_log_counts(d_mats[state], costmap=costmap, metric=metric)
        logn_list = execute_many([(counts_job, state) for state in states])
        logn_mats = dict(zip(states, logn_list))
        # Seeds are drawn here, in order, so a seeded run is reproducible.
        paths_ij = [bfs.sample_path(d, logn_mats[s], s, t, costmap=costmap,
                                    metric=metric, seed=random.getrandbits(32))
                    for d, s, t in tqdm(jobs, leave=False)
                    if not np.isinf(d[t])]

    else:
        raise ValueError(cfg.path_choice)

    paths_xy = [dist_grid.xy(p_ij) for p_ij in paths_ij]

    num_reachable = len(paths_ij)

    paths_xy = [trim_polyline(p) for p in paths_xy]
    paths_xy = [p for p in paths_xy if 3 < len(p)]
    paths_xy = [p for p in paths_xy if cfg.path_len_min < polyline_length(p) < cfg.path_len_max]

    log.info('%d paths collected from %d possible and %d reachable',
             len(paths_xy), num_possible, num_reachable)

    return paths_xy
