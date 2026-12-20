import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import stackarrs
import torch

from .. import stats
from ..config import DatasetConfig, parse_args
from ..lisa.located_grid import LocatedGrid
from ..lisa.occupancy_grid import OccupancyGrid
from ..polylines import dedupe, sort_vertices, split_along, unit_grid
from ..utils import arguments_in_traceback, divisible
from .marching_square import march
from .segorder import order_segments

OG_UNKNOWN  = OccupancyGrid.UNKNOWN
OG_OCCUPIED = OccupancyGrid.OCCUPIED
OG_FREE     = OccupancyGrid.FREE

@dataclass(frozen=True)
class Grids:
    "Scales and grids to split segments along, from the dataset geometry"
    ogm_scale:       np.ndarray
    embedding_scale: np.ndarray
    dice_grid:       np.ndarray
    vertex_grid:     np.ndarray

    @classmethod
    def from_dataset(cls, dataset: DatasetConfig) -> 'Grids':

        ogm_scale = np.broadcast_to(dataset.dataset_scale, (2,))
        *ogm_shape, im_c = dataset.image_shape
        assert im_c == 1

        embedding_scale  = np.broadcast_to(dataset.embedding_scale,  [2])
        vertex_grid_size = np.broadcast_to(dataset.vertex_grid_size, [2])

        assert divisible(vertex_grid_size[0] - 1, dataset.dicing_grid_size - 1)

        dice_grid = dataset.dicing_grid_scale * unit_grid(dataset.dicing_grid_size) / 2
        dice_grid.flags.writeable = False

        # Use a slightly larger grid
        V = vertex_grid_size[0].item() + 2
        S = embedding_scale[0].item()
        vertex_grid = S * (1 + 1/V) / 2 * unit_grid(V)
        vertex_grid.flags.writeable = False

        return cls(ogm_scale, embedding_scale, dice_grid, vertex_grid)


@stats.measure_func
def filter_in_range(segs, embedding_scale):
    in_range = np.abs(segs) < embedding_scale/2.0
    return segs[in_range.all(axis=(-2, -1))]


@stats.measure_func
@arguments_in_traceback
def update_item(item, grids: Grids):

    ogm_scale = grids.ogm_scale

    assert np.allclose(item['gridmap_scale'][0], ogm_scale)

    segments   = item['nearest_segments']
    ogm_cells  = item['gridmap_cells'][0]
    ogm_origin = np.r_[0.0, 0.0]
    ogm        = OccupancyGrid(ogm_cells,
                               origin_xy=ogm_origin,
                               scale_xy=ogm_scale)

    recovered = item.pop('recovered')
    recovered, target = diff(ogm, segments, recovered, grids)

    item = item.copy()
    item['input_segments'] = recovered
    item['predict_segments'] = target

    return item


@stats.measure_func
def diff(ogm, segments, recovered, grids: Grids):

    lg = LocatedGrid([],
                     origin_xy=np.r_[0.0, 0.0],
                     scale_xy=ogm.scale_xy,
                     scale_ij=ogm.scale_ij_or_shape)

    sort_vertices(recovered)
    recovered = lg.xy(lg.ij(recovered, dtype=np.int64, floor=True))
    recovered = dedupe(recovered)

    keep_grid = np.ones(ogm.shape, dtype=np.bool_).squeeze()
    keep_grid[0 < (ogm & OG_OCCUPIED)] = False

    segsplit = split_along(segments, grids.vertex_grid)
    segsplit = filter_in_range(segsplit, grids.embedding_scale)
    segsplit_ij = lg.ij(segsplit, dtype=np.int64)

    keep_verts = keep_grid[segsplit_ij[..., 0], segsplit_ij[..., 1]]
    keep_segs = np.any(keep_verts, axis=-1)
    segsplit_keep = segsplit[keep_segs]

    # segsplit_keep is a lot of nearly one cell long segments, dedupe them to
    # make long segments.
    target = dedupe(segsplit_keep)

    # Align these target segments to pixel centers, and deduplicate. This
    # removes overlap in segments due to discretization. It is important to do
    # this AFTER joining the short segments to reduce discretization errors.
    target = lg.xy(lg.ij(target, dtype=np.int64, floor=True))
    target = dedupe(target)

    # Dice 'em
    recovered = split_along(recovered, grids.dice_grid)
    target    = split_along(target,    grids.dice_grid)

    # Split at self intersections (from dicing)
    recovered = split_along(recovered, recovered)
    target    = split_along(target,    target)

    # Reorder segments
    recovered = order_segments(recovered, order='distance')
    target    = order_segments(target,    order='distance')

    return recovered, target


def dilate_occupied_into_unknown(ogm_cells) -> None:

    ogm_cells_pad = torch.nn.functional.pad(ogm_cells, (1, 1, 1, 1), value=0)
    h, w = ogm_cells_pad.shape[-2:]

    window_steps = [(-1, 0), (+1, 0), (0, -1), (0, +1)]
    windows = [ogm_cells_pad[..., 1+si:h-1+si, 1+sj:w-1+sj] for si, sj in window_steps]
    neighbor_bits = windows[0].clone()
    for window in windows[1:]:
        neighbor_bits |= window

    occupy_cells  = (ogm_cells == OG_UNKNOWN)
    occupy_cells &= (neighbor_bits & (OG_OCCUPIED | OG_FREE)) == OG_OCCUPIED

    ogm_cells[occupy_cells] = OG_OCCUPIED


def recover_all(ogm_cells, scale) -> list[np.ndarray]:
    dilate_occupied_into_unknown(ogm_cells)
    ogm_unknown = ogm_cells == OG_UNKNOWN
    ogm_occupied = 0 < (ogm_cells & OG_OCCUPIED)
    recovered_grids, masks = march(ogm_occupied.float(), mask=ogm_unknown)
    recovered_grids *= scale
    return [grid[mask].numpy(force=True) for (grid, mask) in zip(recovered_grids, masks)]


_ap = argparse.ArgumentParser()
_ap.add_argument('--debug', '-d', default=False, action='store_true')
_ap.add_argument('--test-item-num', type=int, help='Test a specific item number')
_ap.add_argument('dirs', nargs='+', type=Path, help='Stacked array directories to show')


def process_dir(dirpath, grids: Grids, device='cuda', *, chunk_size=128):
    full_index = stackarrs.load(dirpath)
    full_items = []
    num_items = full_index['num_items']

    item_nums = range(num_items)

    if sys.stdout.isatty():
        print('processing', dirpath)
        try:
            from tqdm.auto import tqdm
        except ImportError:
            pass
        else:
            item_nums = tqdm(item_nums, 'processing items', leave=False, smoothing=0.01)

    item_nums = iter(item_nums)

    for index in stackarrs.chunked_subindexes(full_index, num_items_chunk=chunk_size):

        scale      = torch.as_tensor(grids.ogm_scale/2.0, device=device)
        ogm_cells  = torch.tensor(index['arrays']['gridmap_cells'], device=device)
        recovereds = recover_all(ogm_cells, scale)

        items = stackarrs.iter_items(index)

        full_items.extend([update_item(dict(item, item_num=item_num, recovered=recovered), grids)
                          for item, recovered, item_num in zip(items, recovereds, item_nums)])

    stackarrs.save(full_index.dirpath, full_items, overwrite=True)


def test_item_num(dirpath, grids: Grids, item_num, device='cuda'):

    print('testing annotation of a specific item number')
    print('processing', dirpath)
    print('item_num', item_num)

    index      = stackarrs.load(dirpath)
    item       = stackarrs.entry_item(index, index['entries'][item_num])
    scale      = torch.as_tensor(grids.ogm_scale/2.0, device=device)
    ogm_cells  = torch.tensor(item['gridmap_cells'], device=device)
    [recovered] = recover_all(ogm_cells, scale)

    update_item(dict(item, item_num=item_num, recovered=recovered), grids)


@torch.no_grad()
def main(args=None):
    import logcolor  # type: ignore[import-untyped]
    cfg, args = parse_args(args, parser=_ap)
    logcolor.basic_config(level=logging.DEBUG if args.debug else logging.INFO)

    grids = Grids.from_dataset(cfg.dataset)

    if not args.test_item_num:
        jobs = [(process_dir, path, grids, cfg.device) for path in args.dirs]
    else:
        [path] = args.dirs  # --test-item-num only works with one path
        jobs = [(test_item_num, path, grids, args.test_item_num, cfg.device)]

    #from ..utils import execute_many
    #list(execute_many(jobs))
    for f, *a in jobs:
        arguments_in_traceback(f)(*a)


if __name__ == "__main__":
    main()
