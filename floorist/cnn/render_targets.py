import argparse
import logging
import sys
from pathlib import Path
from typing import Iterable, cast

import numpy as np
import torch

from .. import stats
from ..dataset import Dataset, expand_paths, write_sidecar
from ..polylines import rasterize_segs
from ..types import ExampleItem

log = logging.getLogger(__package__)


def normalized_segments(item: ExampleItem) -> np.ndarray:
    segments  = item['nearest_segments']
    ogm_scale = item['gridmap_scale']
    segments_norm = segments / ogm_scale
    return segments_norm


@stats.measure_func
def render_target_gridmap(item: ExampleItem) -> np.ndarray:
    ogm_cells = np.atleast_3d(item['gridmap_cells'])
    assert ogm_cells.shape[-1] == 1
    segments_norm = normalized_segments(item)
    target_gridmap = rasterize_segs(segments_norm, ogm_cells.shape, dtype=np.uint8)
    return target_gridmap[..., 0]


_ap = argparse.ArgumentParser()
_ap.add_argument('--debug', '-d', default=False, action='store_true')
_ap.add_argument('--overwrite', '-f', default=False, action='store_true')
_ap.add_argument('--test-item-num', type=int, help='Test a specific item number')
_ap.add_argument('dirs', nargs='+', metavar='PATH', help='Dataset files, directories or globs')

fields = ('gridmap_cells', 'gridmap_scale')


def load_item(ds: Dataset, i: int) -> ExampleItem:
    "Row i with the nearest segments, which are recomputed from the floor plan"
    return cast(ExampleItem, dict(ds.row(i, fields), nearest_segments=ds.nearest_segments(i)))


def process_dir(dirpath: Path, *, overwrite: bool = False):

    log.info('processing %s', dirpath)

    ds = Dataset(dirpath)

    if not overwrite and 'target_gridmap' in ds:
        log.warning('skipping, field already exists')
        return

    num_items = len(ds)

    item_nums: Iterable[int]
    item_nums = range(num_items)

    if sys.stdout.isatty():
        try:
            from tqdm.auto import tqdm
        except ImportError:
            pass
        else:
            item_nums = tqdm(item_nums, 'processing items', leave=False, smoothing=0.01)

    item_nums = iter(item_nums)

    arrays = [render_target_gridmap(load_item(ds, i)) for i in item_nums]

    if not arrays:
        log.warning('skipped: no items')
        return

    write_sidecar(dirpath, 'target_gridmap', {'target_gridmap': arrays}, overwrite=True)


def test_item_num(dirpath, item_num, *, overwrite=None) -> None:

    log.info('testing annotation of a specific item number')
    log.info('processing %s', dirpath)
    log.info('item_num %d', item_num)

    item = load_item(Dataset(dirpath), item_num)
    im = render_target_gridmap(item)

    from matplotlib import pyplot as plt

    #plt.switch_backend('module://imgcat.mpl_backend')

    print('  a) Show differences between target and context gridmap')
    print('  b) Show target gridmap and segments overlaid')
    if input('Choose [ab] ') != 'b':
        from ..lisa.occupancy_grid import OccupancyGrid
        occupied_target = (im == 0)
        occupied_gridmap = 0 < (item['gridmap_cells'] & OccupancyGrid.OCCUPIED)

        im = np.stack((~occupied_target,
                       ~occupied_gridmap,
                       np.ones_like(occupied_target)), axis=-1).astype(np.uint8)*255

        plt.imshow(im, interpolation='nearest', extent=(-0.5, 0.5, -0.5, 0.5))

        import matplotlib.patches as mpatches
        patches = [mpatches.Patch(facecolor='#FFFFFF', edgecolor='k', linewidth=0.5, label='Not occupied'),
                   mpatches.Patch(facecolor='#FF00FF', edgecolor='k', linewidth=0.5, label='Only context'),
                   mpatches.Patch(facecolor='#00FFFF', edgecolor='k', linewidth=0.5, label='Only gridmap'),
                   mpatches.Patch(facecolor='#0000FF', edgecolor='k', linewidth=0.5, label='Occupied in both')]

        plt.legend(handles=patches, handlelength=1, handleheight=1, handletextpad=0.5, loc='best')

    else:
        from ..polylines import plot_path
        plt.imshow(im, cmap='gray', interpolation='nearest', extent=(-0.5, 0.5, -0.5, 0.5))
        plot_path(normalized_segments(item))

    plt.tight_layout()
    plt.show()


@torch.no_grad()
def main():
    args = _ap.parse_args()
    logging.root.setLevel(logging.DEBUG if args.debug else logging.INFO)

    paths = expand_paths(args.dirs)

    if args.test_item_num is None:
        jobs = [(process_dir, path) for path in paths]
    else:
        [path] = paths  # --test-item-num only works with one path
        jobs = [(test_item_num, path, args.test_item_num)]

    #from ..utils import execute_many
    #list(execute_many(jobs))
    for f, *a in jobs:
        f(*a, overwrite=args.overwrite)
        #arguments_in_traceback(f)(*a)


if __name__ == "__main__":
    main()
