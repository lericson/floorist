#!/usr/bin/env python
# coding: utf-8

import argparse
import json
import logging
import random
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import numpy as np
from scipy.spatial import KDTree  # type: ignore[import-untyped]

from .. import floorplans, floorplans_kth, stats
from ..config import Config, DatasetConfig, SamplerConfig, parse_args, to_dict
from ..dataset import SUFFIX, Plan, Writer, schema_columns, select_nearest
from ..polylines import dedupe, distance_lines_points, extend_segments, njit
from ..utils.execute import default_max_workers, execute_ordered
from .lidar import LIDAR, LIDARScan, lidar_scan
from .occupancy_grid import OccupancyGrid, render_gridmap

Position: TypeAlias = np.ndarray
PointCloud: TypeAlias = np.ndarray
SegmentArray: TypeAlias = np.ndarray

log = logging.getLogger(__name__)


@dataclass
class Environment:
    floorplan: floorplans.FloorPlan
    lidar:     LIDAR
    sampler:   SamplerConfig

    def __post_init__(self):
        if self.floorplan is None:
            return
        from ..sample import extract_segments
        extract = extract_segments(self.floorplan, transparency=True,
                                   cluster_points_dist=self.sampler.cluster_points_dist,
                                   trim_min_cost=self.sampler.trim_min_cost)
        self.extract          = extract
        self.occlusions       = extend_segments(extract.walls, 1e-3)
        self.outlines         = extract.outlines
        self.windows_interior = extract.windows_interior
        self.windows_exterior = extract.windows_exterior
        self.segments         = extract.walls.copy()
        self.segments         = dedupe(self.segments)

    def lidar_scan(self, x, y):
        return lidar_scan(self.lidar, self.occlusions, x, y)

    @property
    def floorplan_filepath_str(self):
        if self.floorplan is not None:
            return str(self.floorplan.filepath)


@dataclass
class Sample:
    env:           Environment
    scan:          LIDARScan
    wall_points:   PointCloud
    window_points: PointCloud
    gridmap:       OccupancyGrid
    near_segments: SegmentArray

    @property
    def position(self) -> Position:
        return self.scan.position

    def to_dict(s) -> dict:
        "Columns of the sample, without the annotation"
        return {'scan_position':    s.position,
                'scan_points':      s.scan.points,
                'gridmap_origin':   s.gridmap.origin_xy,
                'gridmap_rotation': s.gridmap.rotation_xy,
                'gridmap_rotmat':   s.gridmap.rotmat_xy,
                'gridmap_scale':    s.gridmap.scale_xy,
                'gridmap_cells':    np.asarray(s.gridmap)}


@njit
def is_inside(points, origin, sidelen):
    n = len(points)
    result = np.zeros(n, dtype=np.bool_)
    hx, hy = sidelen[0]/2, sidelen[1]/2
    for i in range(n):
        result[i] = (np.abs(points[i, 0] - origin[0]) < hx and
                     np.abs(points[i, 1] - origin[1]) < hy)
    return result


def samples_iter(env, path, dataset: DatasetConfig):

    ogm_scale = np.broadcast_to(dataset.dataset_scale, (2,))
    *ogm_shape, im_c = dataset.image_shape
    assert im_c == 1

    segs = env.segments

    #seen = np.zeros(len(segs), dtype=np.bool_)
    scans = [None] * len(path)
    all_wall_hits   = np.zeros((0, 2))
    all_window_hits = np.zeros((0, 2))

    max_scan_dist = np.linalg.norm(ogm_scale/2) + env.lidar.r_max

    path_tree = KDTree(path)

    for t, (x, y) in stats.timed_iter(enumerate(path), name='sampling loop'):

        scan = env.lidar_scan(x, y)

        with stats.timed('compute parameters'):

            # Find walls by which rays terminated.
            wall_hits = scan.points[scan.hits]

            # Find window points from wall points (windows < walls.) Only
            # windows within reach of the LIDAR can be near a hit.
            windows = env.windows_exterior
            d_pos = distance_lines_points(windows, scan.position[None])[:, 0]
            windows = windows[d_pos < env.lidar.r_max + 1.0]
            d = distance_lines_points(windows, wall_hits)
            # TODO Magic Constant
            window_hits = wall_hits[np.any(d < 5e-2, axis=0)]
            del d

            scans[t] = scan
            all_wall_hits   = np.concatenate((  all_wall_hits,   wall_hits))
            all_window_hits = np.concatenate((all_window_hits, window_hits))

            #nearby_scans = [s for s in scans if dist(s, (x, y)) < max_scan_dist]
            nearby_scan_inds = path_tree.query_ball_point(scan.position, r=max_scan_dist)
            # Make sure t is last
            t_ind = nearby_scan_inds.index(t)
            nearby_scan_inds[t_ind], nearby_scan_inds[-1] = nearby_scan_inds[-1], t
            nearby_scans = [scans[i] for i in nearby_scan_inds if scans[i] is not None]

            wall_hits_inside   = all_wall_hits[is_inside(all_wall_hits, scan.position, ogm_scale)]
            window_hits_inside = all_window_hits[is_inside(all_window_hits, scan.position, ogm_scale)]

        assert nearby_scans[-1] is scan

        gridmap = render_gridmap(nearby_scans, wall_hits_inside, window_hits_inside,
                                 scale=ogm_scale, shape=ogm_shape)

        with stats.timed('segment selection'):
            near_segs = select_nearest(segs, gridmap.origin_xy, gridmap.rotmat_xy,
                                       dataset.max_num_segments_sample)

        yield Sample(env,
                     scan,
                     # No copy needed, these are replaced, never modified.
                     all_wall_hits,
                     all_window_hits,
                     gridmap,
                     near_segs.reshape(-1, 2, 2))


def path_columns(env, path, dataset: DatasetConfig) -> dict[str, list]:
    "Annotated samples along *path*, as columns of per-sample arrays"
    from ..g2.annotate_ms import Grids, annotate

    samples = list(samples_iter(env, path, dataset))
    if not samples:
        return {}

    dicts   = [s.to_dict() for s in samples]
    columns = {k: [d[k] for d in dicts] for k in dicts[0]}

    # Marching squares over the whole path at once. It is cheap next to the
    # LIDAR simulation, so it runs here in the worker, on CPU.
    cells = np.stack(columns['gridmap_cells'])
    columns['input_segments'], columns['predict_segments'] = \
        annotate(cells, [s.near_segments for s in samples], Grids.from_dataset(dataset), device='cpu')

    return columns


def _init_worker():
    # Many workers, small images: one torch thread each.
    import torch
    torch.set_num_threads(1)


_ap = argparse.ArgumentParser()
_ap.add_argument('filenames', nargs='+', type=Path, help='XML or SVG files to show')
_ap.add_argument('--single', '-1', default=False, action='store_true', help='No multithreading')
_ap.add_argument('--force', '-f', default=False, action='store_true', help='Overwrite existing')
_ap.add_argument('--output-dir', '-o', type=Path, default=Path('.'),
                 help='Write OUTPUT_DIR/<building>_<plan>.arrow (default: current directory)')
_ap.add_argument('--print-timing', default=False, action='store_true', help='Print timing after run')
_ap.add_argument('--seed', default=None, type=int, help='Seed random generators (per floor plan)')
_ap.add_argument('--paths', type=Path, metavar='DIR',
                 help='Read the robot paths of each floor plan from DIR/<plan>.json if it exists, '
                      'otherwise sample them and write that file')
_ap.add_argument('--threads', default=False, action='store_true',
                 help='Sample in threads instead of processes (slower, but --print-timing sees it all)')


def lidar_from_config(cfg: SamplerConfig) -> LIDAR:
    return LIDAR(num_points=cfg.lidar_num_points, r_max=cfg.lidar_r_max)


def main():
    #ds = datasets.load('kth:' + str(Path.home() / 'ds' / 'KTH_CampusValhallavagen_Floorplan_Dataset_RAW' / '**' / '*.xml'))
    #ds = datasets.load('kth:' + str(Path.home() / 'ds' / 'KTH_CampusValhallavagen_Floorplan_Dataset_RAW' / 'A0043022' / '*.xml'))
    #ds.xmls = [random.choice(ds.xmls)]
    #ds.xmls = ['/home/lericson/ds/KTH_CampusValhallavagen_Floorplan_Dataset_RAW/A0043022/50052755.xml']
    #print(ds.xmls)
    #ds.xmls = ['/home/lericson/ds/KTH_CampusValhallavagen_Floorplan_Dataset_RAW/A0043022/50052755.xml']
    #ds.xmls = ['/home/lericson/ds/KTH_CampusValhallavagen_Floorplan_Dataset_RAW/A0043022/50052752.xml']

    cfg, args = parse_args(parser=_ap)
    cfg.save('config_sampler.toml', header='Resolved config of floorist.lisa')

    floorplans = floorplans_kth.load_all(args.filenames)

    if args.single:
        from floorist.utils.execute import force_single
        force_single()

    lidar = lidar_from_config(cfg.sampler)

    # Sampling holds the GIL a lot, so use processes. One pool for all floor
    # plans, starting workers is slow.
    if args.threads:
        pool = ThreadPoolExecutor(max_workers=default_max_workers)
    else:
        pool = ProcessPoolExecutor(max_workers=default_max_workers, initializer=_init_worker)

    with pool:
        for i, floorplan in enumerate(floorplans):
            log.info(f'[{i+1}/{len(floorplans)}] processing {floorplan.filepath}')
            process_floorplan(args, cfg, floorplan, lidar, pool)

    if args.print_timing:
        stats.print_summary()
        stats.clear(local=False)


def plan_name(floorplan) -> str:
    return f"{floorplan.filepath.parent.name}_{floorplan.filepath.stem}"


def save_paths(filename: Path, paths: list[np.ndarray], *, plan: str) -> None:
    "Write *paths* (each an (N, 2) array of positions) to a JSON file"
    filename.parent.mkdir(parents=True, exist_ok=True)
    with open(filename, 'w') as f:
        json.dump({'format': 'floorist-paths', 'version': 1, 'plan': plan,
                   'paths': [np.asarray(path).tolist() for path in paths]}, f)


def load_paths(filename: Path) -> list[np.ndarray]:
    with open(filename) as f:
        obj = json.load(f)
    assert obj.get('format') == 'floorist-paths', f'{filename} is not a paths file'
    return [np.array(path, dtype=np.float64) for path in obj['paths']]


def process_floorplan(args, cfg: Config, floorplan, lidar, pool):
    from .path_sampler import sample_paths

    out_path = args.output_dir / f'{plan_name(floorplan)}{SUFFIX}'
    if not args.force and out_path.exists():
        log.warning('%s exists, skipping (--force?)', out_path)
        return

    # Seed per floor plan so output does not depend on which other floor
    # plans are processed. Workers below draw no random numbers.
    if args.seed is not None:
        name = f"{floorplan.filepath.parent.name}/{floorplan.filepath.name}"
        seed = (args.seed, zlib.crc32(name.encode()))
        random.seed(str(seed))
        np.random.seed(seed)

    paths_file = args.paths / f'{plan_name(floorplan)}.json' if args.paths else None
    if paths_file and paths_file.exists():
        paths = load_paths(paths_file)
        log.info('read %d paths from %s', len(paths), paths_file)
    else:
        paths = sample_paths(floorplan, cfg.sampler)
        random.shuffle(paths)
        if cfg.sampler.max_num_paths:
            paths = paths[:cfg.sampler.max_num_paths]
        if paths_file:
            save_paths(paths_file, paths, plan=plan_name(floorplan))

    env = Environment(floorplan, lidar, cfg.sampler)

    dataset_cfg = to_dict(cfg.dataset)
    dataset_cfg.pop('paths', None)
    plan = Plan(plan=plan_name(floorplan), source=str(floorplan.filepath), walls=env.segments,
                config={'dataset': dataset_cfg, 'sampler': to_dict(cfg.sampler)},
                created_by='floorist.lisa', extra={'seed': args.seed})

    log.info(f'generating data from {len(paths)} sampled paths')
    jobs = [(path_columns, env, path, cfg.dataset) for path in paths]
    num_items = 0
    with Writer(out_path, schema_columns(cfg.dataset.image_shape), plan.to_json(),
                overwrite=args.force) as writer:
        for columns in execute_ordered(jobs, executor=pool):
            if not columns:
                continue
            n = len(columns['gridmap_cells'])
            columns['item_num'] = np.arange(num_items, num_items + n)
            num_items += n
            writer.write(columns)
    log.info('%d samples written to %s', num_items, out_path)


if __name__ == "__main__":
    main()
