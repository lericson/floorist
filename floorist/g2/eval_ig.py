import argparse
import logging
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import (Iterable, Iterator, Literal, Mapping, TypeAlias, TypedDict,
                    cast)

import logcolor  # type: ignore[import-untyped]
import numpy as np
import numpy_madvise
import stackarrs
import torch
from scipy import ndimage  # type: ignore[import-untyped]
from scipy.cluster.vq import kmeans2  # type: ignore[import-untyped]
from sklearn.cluster import DBSCAN  # type: ignore[import-untyped]

from ..config import Config, DatasetConfig, parse_args
from ..lisa.lidar import LIDAR, lidar_scan
from ..lisa.occupancy_grid import OccupancyGrid, render_gridmap
from ..polylines import extend_segments, njit
from ..types import ExampleItem
from .loader import expand_dataset_spec

log = logging.getLogger(__name__)


OGV_UNKNOWN    = OccupancyGrid.UNKNOWN
OGV_FREE       = OccupancyGrid.FREE
OGV_OCCUPIED   = OccupancyGrid.OCCUPIED
OGV_WINDOW     = OccupancyGrid.WINDOW
OGV_UNKNOWN_XP = OccupancyGrid.UNKNOWN_XP


def neighbor_windows(grid: np.ndarray,
                     *,
                     neighbors: Iterable[tuple[int, int]] | None = None,
                     k: int = 1) -> list[np.ndarray]:

    h, w = grid.shape

    if neighbors is None:
        neighbors = [(di, dj)
                     for di in range(-k, k + 1)
                     for dj in range(-k, k + 1)]

    return [grid[...,
                 k + di : h + di - k,
                 k + dj : w + dj - k]
            for di, dj in neighbors]


@njit
def has_only_bits(arr, mask):
    return arr == mask


@njit
def has_any_bits(arr, mask):
    assert mask != 0
    return (arr & mask) != 0


@njit
def has_bits(arr, mask):
    assert mask != 0
    return has_only_bits((arr & mask), mask)


def frontier_cells(ogm_cells):

    ogm_cells = ogm_cells.copy()

    # Must label UNKNOWN as something other than zero.
    ogm_cells[has_only_bits(ogm_cells, OGV_UNKNOWN)] = OGV_UNKNOWN_XP

    assert not np.any(ogm_cells == 0)

    # Remove single-pixel holes in free space
    free = has_bits(ogm_cells, OGV_FREE)
    pattern1 = np.array([[0, 1, 0],
                         [1, 0, 1],
                         [0, 1, 0]])
    pattern2 = np.array([[0, 0, 0],
                         [0, 1, 0],
                         [0, 0, 0]])
    holes = ndimage.binary_hit_or_miss(free, pattern1, pattern2)
    free[holes] = True

    ogm_cells[free] = OGV_FREE

    # 4-connected
    nbors = [(di, dj) for di in range(-1, 2) for dj in range(-1, 2)]
    nbrhoods = neighbor_windows(ogm_cells, neighbors=nbors)
    nbrhood_bits = np.bitwise_or.reduce(nbrhoods, axis=0)
    frontiers = has_bits(nbrhood_bits, (OGV_FREE | OGV_UNKNOWN_XP))
    frontiers_pad = np.pad(frontiers, [[1, 1], [1, 1]])
    frontiers_pad[has_bits(ogm_cells, OGV_UNKNOWN_XP)] = False
    frontiers_pad[has_bits(ogm_cells, OGV_OCCUPIED)]   = False

    return frontiers_pad


class Evaluation(TypedDict):
    metrics: np.ndarray
    centers: np.ndarray

eval_keys: list[Literal['centers', 'metrics']] = ['centers', 'metrics']

@njit
def _count_not_eq(grid, value):
    num = 0
    for a, b in np.nditer((grid, value)):
        if a != b:
            num += 1
    return num

@njit
def _count_eq(grid, value):
    num = 0
    for a, b in np.nditer((grid, value)):
        if a == b:
            num += 1
    return num

@njit
def _count_unknown_known(old, new):
    return np.count_nonzero((old == OGV_UNKNOWN) & (new != OGV_UNKNOWN))


metric_funcs = {'ig_any':       lambda renders, new: _count_not_eq(renders['old'], new),
                'ig_seen':      lambda renders, new: _count_unknown_known(renders['old'], new),
                'num_occupied': lambda renders, new: _count_eq(new, OGV_OCCUPIED),
                'num_free':     lambda renders, new: _count_eq(new, OGV_FREE),
                'num_correct':  lambda renders, new: _count_eq(renders['gt'], new)}

metric_names = list(metric_funcs)

Renders: TypeAlias = Mapping[str, OccupancyGrid]


def calc_metrics(renders: Renders) -> list[list[int]]:
    return [[func(renders, grid) for grid in renders.values()] for func in metric_funcs.values()]


def evaluate(item: ExampleItem, *, args: argparse.Namespace, dataset: DatasetConfig, lidar: LIDAR) -> Evaluation:

    # Occupancy grid

    embedding_scale = np.broadcast_to(dataset.embedding_scale, [2])

    assert np.all(item['gridmap_scale'] == embedding_scale), (item['gridmap_scale'], embedding_scale)

    ogm_scale  = item['gridmap_scale'][0]
    ogm_origin = item['gridmap_origin'][0]

    ogm = OccupancyGrid(item['gridmap_cells'][0].copy().squeeze(),
                        origin_xy=ogm_origin,
                        scale_xy=ogm_scale)

    # Segment sets

    segment_sets = {'old':   None,
                    'gt':    item['nearest_segments'],
                    'input': item['input_segments']}

    for key in args.keys:
        segments_key = cast(Mapping[str, np.ndarray], item)[f'{args.key_prefix}{key}']
        segment_sets[key] = np.concatenate((item['input_segments'], segments_key))

    # Empty return value
    empty_eval = Evaluation(centers=np.empty((0, 2), dtype=float),
                            metrics=np.empty((0, len(metric_names), len(segment_sets)), dtype=np.int_))

    # ## Frontier Clustering

    frontiers = frontier_cells(ogm)

    if not np.any(frontiers):
        log.warning('  item %d has no frontier cells', item['item_num'][0])
        return empty_eval

    h, w = frontiers.shape
    I = np.arange(h)[:, None] + 0.5
    J = np.arange(w)[None, :] + 0.5
    I, J = np.broadcast_arrays(I, J)
    coords_ij = np.stack((I, J), axis=-1)
    dbscan = DBSCAN(eps=2.0).fit(coords_ij[frontiers])

    labels = np.zeros_like(frontiers, dtype=np.int64)
    labels[frontiers] = dbscan.labels_ + 1

    label_inds = np.arange(dbscan.labels_.max() + 1) + 1

    if not len(label_inds):
        log.warning('  frontier dbscan found no clusters in item %d', item['item_num'][0])
        return empty_eval

    log.debug('  found %d frontier clusters', len(label_inds))

    # **Remove small frontiers**

    min_pixels = 3
    label_num_pixels = ndimage.labeled_comprehension(
        np.ones_like(labels), labels, label_inds, np.sum, int, 0)
    keep = min_pixels <= label_num_pixels

    #print(label_num_pixels)
    #print('remove:', label_inds[~keep])
    log.debug('  removing %d small frontiers', len(label_inds[~keep]))

    label_inds = label_inds[keep]
    keep_lut = np.zeros(labels.max() + 1, dtype=np.bool_)
    keep_lut[list(label_inds)] = True
    labels[~keep_lut[labels]] = 0
    label_num_pixels = label_num_pixels[keep]

    # **Find CoM for each label**

    centers = ndimage.center_of_mass(0 < labels, labels, label_inds)
    centers = np.array(centers)

    # **Remove frontiers near boundary**

    margin = 5
    h, w = labels.shape
    keep = (((margin < centers[:, 0]) & (centers[:, 0] < h - margin)) &
            ((margin < centers[:, 1]) & (centers[:, 1] < w - margin)))

    log.debug('  removing %d frontiers near boundary', len(label_inds[~keep]))

    label_inds = label_inds[keep]
    centers = centers[keep]
    keep_lut = np.zeros(labels.max() + 1, dtype=np.bool_)
    keep_lut[list(label_inds)] = True
    labels[~keep_lut[labels]] = 0
    label_num_pixels = label_num_pixels[keep]

    if not len(label_inds):
        log.warning('  no frontier clusters remain in item %d', item['item_num'][0])
        return empty_eval

    # **Align the cluster centers to nearest pixel inside the cluster**

    coords_label = [coords_ij[labels == label] for label in label_inds]

    centers = np.array(
        [coords[np.argmin(np.linalg.norm(coords - center, axis=-1))]
         for coords, center in zip(coords_label, centers)])

    # ## Frontier Splitting

    num_pixels_div = 23
    label_num_points = label_num_pixels // num_pixels_div

    cluster_tuples = zip(range(len(label_inds)), label_inds, coords_label, label_num_points)

    for i, label, coords, num_points in list(cluster_tuples):

        if num_points < 2:
            continue

        new_centers, new_labels = kmeans2(coords, num_points, minit='++')

        new_inds = label_inds.max() + 1 + np.arange(num_points)
        new_num_pixels = np.bincount(new_labels)
        new_num_points = new_num_pixels // num_pixels_div

        # Remove label i
        coords_label     = coords_label[:i] + coords_label[i+1:]
        centers          = centers[label_inds != label]
        label_num_points = label_num_points[label_inds != label]
        label_num_pixels = label_num_pixels[label_inds != label]
        label_inds       = label_inds[label_inds != label]

        # Add new labels
        coords_label.extend([coords[new_labels == j] for j in range(num_points)])
        centers = np.concatenate((centers, new_centers))
        label_num_points = np.concatenate((label_num_points, new_num_points))
        label_num_pixels = np.concatenate((label_num_pixels, new_num_pixels))
        label_inds       = np.concatenate((label_inds      , new_inds      ))
        labels[coords[:, 0].astype(np.int64),
               coords[:, 1].astype(np.int64)] = new_inds[new_labels]

    # **Realign to a pixel in the frontier**

    centers = np.array(
        [coords[np.argmin(np.linalg.norm(coords - center, axis=-1))]
         for coords, center in zip(coords_label, centers)])

    # ## Segment Recovery

    if not 'on-demand ms recovery':

        from floorist.g2 import annotate_ms

        device     = None
        scale      = torch.as_tensor(ogm.scale_xy/2.0, device=device)
        ogm_cells  = torch.as_tensor(ogm[None].copy(), device=device)

        [recovered] = annotate_ms.recover_all(ogm_cells, scale)

        segments   = item['nearest_segments']
        ogm_origin = np.r_[0.0, 0.0]
        ogm        = OccupancyGrid(item['gridmap_cells'][0],
                                   origin_xy=ogm_origin,
                                   scale_xy=ogm_scale)

        recovered, target = annotate_ms.diff(ogm, segments, recovered,
                                             annotate_ms.Grids.from_dataset(dataset))

    elif 'annotated ms':

        recovered = item['input_segments']
        target = item['predict_segments']

    assert len(centers)

    if not len(target):
        log.warning('  empty target sequence')

    centers_xy = ogm.xy(centers - 0.5)
    sx, sy = ogm.scale_xy

    # ## Computing Information Gain with LIDAR Simulation

    h, w = ogm.shape
    pad_h, pad_w = h//2, w//2
    ogm_pad = np.pad(ogm, [[pad_h, pad_h], [pad_w, pad_w]])
    p0, p1 = ogm.xy(np.array([[h + pad_h, 0 - pad_w],
                              [0 - pad_h, w + pad_w]]) - 0.5)

    ogm_pad = OccupancyGrid(ogm_pad,
                            scale_xy=(p1 - p0),
                            origin_xy=ogm.origin_xy)

    def render(segments, center, *, lidar=lidar, ogm_pad=ogm_pad):

        if segments is None:
            return ogm_pad

        segments = extend_segments(segments, 1e-3)
        segments = segments + ogm_pad.origin_xy

        scan = lidar_scan(lidar, segments, *center)

        return render_gridmap([scan],
                              cells=ogm_pad.copy(),
                              wall_points=scan.points[scan.hits],
                              window_points=[],
                              origin=ogm_pad.origin_xy,
                              scale=ogm_pad.scale_xy,
                              shape=ogm_pad.shape,
                              recover_axes=False)

    metrics = list[list[list[int]]]()

    for center in centers_xy:
        renders = {name: render(segments, center) for name, segments in segment_sets.items()}
        metrics.append(calc_metrics(renders))

    return Evaluation(metrics=np.array(metrics),
                      centers=np.array(centers_xy))


_ap = argparse.ArgumentParser()
_ap.add_argument('--debug', '-D', default=False, action='store_true')
_ap.add_argument('--only-test-set', '-t', default=False, action='store_true')
_ap.add_argument('--write-dirpaths', '-w', type=Path, metavar='FILE',
                 help='Write computed dirpaths to FILE')
_ap.add_argument('--progress', action='store_true', default=sys.stdout.isatty())
_ap.add_argument('--force', '-f', action='store_true')
_ap.add_argument('--input-key-prefix', '-p', dest='key_prefix', default='output_test_')
_ap.add_argument('--input-key', '-k', dest='keys', required=True, default=[], action='append', type=str)
_ap.add_argument('--output-key', '-o', dest='output_key')
_ap.add_argument('--dataset-dirs', '-d', dest='dataset_spec', nargs='+', type=str,
                 help='sample directories (default: dataset.paths)')


try:
    from tqdm.auto import tqdm as tqdm_actual
except ImportError:
    have_tqdm = False
    def tqdm(it, *a, **kw):
        return it
    @contextmanager
    def logging_redirect_tqdm():
        yield
else:
    from tqdm.contrib.logging import logging_redirect_tqdm
    have_tqdm = True
    def tqdm(it, *a, **kw):
        return tqdm_actual(it, *a, **kw)


def main():

    cfg, args = parse_args(parser=_ap)

    logcolor.basic_config(level=logging.DEBUG if args.debug else logging.INFO)

    np.seterr(all='raise')

    dataset_spec = expand_dataset_spec(args.dataset_spec or cfg.dataset.paths)

    assert dataset_spec

    if args.only_test_set:

        from .loader import split, exrefs_iter
        exrefs = exrefs_iter(dataset_spec,
                             modalities=cfg.model.modalities,
                             embedding_scale=cfg.dataset.embedding_scale)
        exrefs_train, exrefs_test = split(exrefs,
                                          fraction=cfg.training.validation_split,
                                          batch_size=cfg.training.batch_size)

        dirpaths_train = {index.dirpath for index, entry in exrefs_train}
        dirpaths_test  = {index.dirpath for index, entry in exrefs_test}

        if (mixed := dirpaths_test & dirpaths_train):
            log.warning('ignoring dirpaths with mixed test/train items: %s', mixed)

        dataset_spec = sorted(dirpaths_test - dirpaths_train)

    if args.write_dirpaths:
        log.info('writing %d dirpaths to %s',
                 len(dataset_spec), args.write_dirpaths)
        with open(args.write_dirpaths, 'w') as file_obj:
            for dirpath in dataset_spec:
                print(str(dirpath), file=file_obj)
        sys.exit(0)

    if args.progress and not have_tqdm:
        log.warning('progress=True but tqdm not installed')

    with logging_redirect_tqdm():
        for dirpath in dataset_spec:
            process_dir(dirpath, args, cfg)

    #index = stackarrs.load('test_catnip')
    #index = stackarrs.load('/ds/kth_floorplans/A0043018/0510040941_A-40.1-805/lidar_samples/')
    #index = stackarrs.load('/ds/kth_floorplans/dataset_30x30_121x121/A0043022_50052754')
    #index = stackarrs.load('/ds/KTH_CampusValhallavagen_Floorplan_Dataset_RAW/A0043004/0510035345_A_40_1_104/lidar_samples2f/')
    #index = stackarrs.load('/ds/KTH_CampusValhallavagen_Floorplan_Dataset_RAW/A0043001/0510034691_Layout1/lidar_samples/')
    #index = stackarrs.load('/ds/KTH_CampusValhallavagen_Floorplan_Dataset_RAW/A0043022/50052754/lidar_samples2c_1m//')
    #index = stackarrs.load('/ds/kth_floorplans/A0043022/50052750/lidar_samples/')

    #import random
    #from glob import glob
    #from floorist.config import dataset_spec
    #filepath = random.choice(dataset_spec[:-10])
    #filepaths = random.choice(glob('/ds/kth_floorplans/*/*/samples_121_stu'))
    #filepath = '/ds/kth_floorplans/A0043012/0510035737_A_40_1_105/samples_121_stu'
    #filepath = '/ds/kth_floorplans/A0043001/0510034689_Layout1/samples_121_15_andy'


def process_dir(dirpath: Path, args: argparse.Namespace, cfg: Config):

    from floorist.lisa.sampler import lidar_from_config
    lidar = lidar_from_config(cfg.sampler)

    force, key_prefix, keys = args.force, args.key_prefix, args.keys
    output_key, progress    = args.output_key, args.progress

    log.info('processing %s', dirpath)

    output_key = '_'.join(*keys) if output_key is None else output_key

    have_output_fields = [field for field in {f'{output_key}_metrics', f'{output_key}_centers'}
                          if stackarrs.has_field(dirpath, field)]

    if have_output_fields:
        if not force:
            log.warning('  already have fields %s, skipped', have_output_fields)
            return
        else:
            log.warning('  already have fields %s, will be overwritten', have_output_fields)

    base_fields = {'gridmap_cells', 'gridmap_origin', 'gridmap_scale',
                   'input_segments', 'nearest_segments', 'predict_segments'}

    segments_fields = {f'{key_prefix}{key}' for key in keys}

    fields = base_fields | segments_fields

    index = stackarrs.load(dirpath, fields=fields)

    if index['num_items'] == 0:
        log.error('  empty index, skipped')
        return

    stackarrs.insert_field(index, 'item_num', np.arange(index['num_items']))

    if (missing := fields - set(index['fields'])):
        log.error('  missing fields: %r, skipped', missing)
        return

    log.info(f'  {index["num_items"]} items')

    for arr in index['arrays'].values():
        numpy_madvise.sequential(arr)

    items_iter: Iterator[ExampleItem]
    items_iter = (cast(ExampleItem, item) for i, item in enumerate(stackarrs.iter_items(index)))

    if progress:
        items_iter = tqdm(items_iter, total=index['num_items'], leave=False)

    evals = [evaluate(item, args=args, dataset=cfg.dataset, lidar=lidar) for item in items_iter]
    output = {f'{output_key}_metrics': [ev['metrics'] for ev in evals],
              f'{output_key}_centers': [ev['centers'] for ev in evals]}

    for field, arrays in output.items():
        stackarrs.save_field(dirpath, field=field, arrays=arrays, overwrite=True)


if __name__ == "__main__":
    main()
