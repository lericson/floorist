import argparse
import logging
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np
import pyarrow as pa
import torch

from .. import stats
from ..config import Config, DatasetConfig, parse_args
from ..dataset import (ColumnSpec, Dataset, Plan, Writer, expand_paths,
                       from_arrow, nearest_segments, to_arrow)
from ..lisa.located_grid import LocatedGrid
from ..lisa.occupancy_grid import OccupancyGrid
from ..polylines import dedupe, sort_vertices, split_along, unit_grid
from ..types import MODALITY_FIELDS
from ..utils import arguments_in_traceback, divisible
from .marching_square import march
from .segorder import order_segments

log = logging.getLogger(__name__)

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
def annotate(ogm_cells: np.ndarray, nearest: Sequence[np.ndarray], grids: Grids,
             device='cpu') -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Input and predict segments of a batch of samples, from their grids
    ogm_cells [N, H, W] and nearest wall segments in each grid's frame."""

    assert len(ogm_cells) == len(nearest)

    if not len(ogm_cells):
        return [], []

    scale      = torch.as_tensor(grids.ogm_scale/2.0, device=device)
    recovereds = recover_all(torch.tensor(ogm_cells, device=device), scale)

    inputs, targets = [], []
    for cells, segments, recovered in zip(ogm_cells, nearest, recovereds):
        ogm = OccupancyGrid(cells, origin_xy=np.r_[0.0, 0.0], scale_xy=grids.ogm_scale)
        recovered, target = diff(ogm, segments, recovered, grids)
        inputs.append(recovered)
        targets.append(target)

    return inputs, targets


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


def recover_all(ogm_cells: torch.Tensor, scale) -> list[np.ndarray]:
    dilate_occupied_into_unknown(ogm_cells)
    ogm_unknown = ogm_cells == OG_UNKNOWN
    ogm_occupied = (ogm_cells & OG_OCCUPIED) > 0
    recovered_grids, masks = march(ogm_occupied.float(), mask=ogm_unknown)
    recovered_grids *= scale
    return [grid[mask].numpy(force=True) for (grid, mask) in zip(recovered_grids, masks)]


_ap = argparse.ArgumentParser(description='Recompute input_segments and predict_segments of '
                              'dataset files. Writes a new file with the other columns as they are, '
                              'and replaces it atomically.')
_ap.add_argument('--debug', '-d', default=False, action='store_true')
_ap.add_argument('--test-item-num', type=int, help='Test a specific item number')
_ap.add_argument('--output-dir', '-o', type=Path, help='Write here (default: replace the input files)')
_ap.add_argument('paths', nargs='+', help='Dataset files, directories or globs')


def process_file(path: Path, out_path: Path, grids: Grids, cfg: Config, device='cpu'):
    from ..config import to_dict

    ds   = Dataset(path, sidecars=False)
    plan = ds.plan

    dataset_cfg = to_dict(cfg.dataset)
    dataset_cfg.pop('paths', None)
    if dataset_cfg != plan.config.get('dataset'):
        log.warning('%s: dataset config differs from the one stored, storing the current one', path)

    # nearest_segments() uses the stored config, since it decided the data.
    new_plan = replace(plan, uuid=Plan(plan='', source='', walls=None).uuid,
                       config=dict(plan.config, dataset=dataset_cfg),
                       created_by='floorist.g2.annotate_ms')

    batches = ds.record_batches()
    if sys.stdout.isatty():
        try:
            from tqdm.auto import tqdm
        except ImportError:
            pass
        else:
            batches = tqdm(batches, f'annotating {path.name}', leave=False)

    columns = {name: ColumnSpec.from_field(f) for name, f in zip(ds._main.schema.names, ds._main.schema)}
    seg_names = (MODALITY_FIELDS['context_segments'], MODALITY_FIELDS['target_segments'])

    with Writer(out_path, columns, new_plan.to_json(), overwrite=True) as w:
        for batch in batches:
            cells   = from_arrow(batch.column('gridmap_cells'), columns['gridmap_cells']).values
            origins = from_arrow(batch.column('gridmap_origin'), columns['gridmap_origin']).values
            rotmats = from_arrow(batch.column('gridmap_rotmat'), columns['gridmap_rotmat']).values
            nearest = [nearest_segments(plan, {'gridmap_origin': o, 'gridmap_rotmat': r})
                       for o, r in zip(origins, rotmats)]
            inputs, targets = annotate(cells, nearest, grids, device=device)
            arrays = {seg_names[0]: to_arrow(inputs, columns[seg_names[0]]),
                      seg_names[1]: to_arrow(targets, columns[seg_names[1]])}
            w.write_batch(pa.RecordBatch.from_arrays(
                [arrays.get(name, batch.column(name)) for name in columns], schema=w.schema))

    log.info('%s: %d rows annotated, written to %s', path, len(ds), out_path)


def test_item_num(path, grids: Grids, item_num, device='cpu'):

    print('testing annotation of a specific item number')
    print('processing', path)
    print('item_num', item_num)

    ds      = Dataset(path)
    cells   = ds.column('gridmap_cells')[item_num]
    nearest = ds.nearest_segments(item_num)
    [recovered], [target] = annotate(cells[None], [nearest], grids, device=device)
    print(f'{len(recovered)} input segments, {len(target)} predict segments')


@torch.no_grad()
def main(args=None):
    cfg, args = parse_args(args, parser=_ap)
    # floorist/__init__.py has set up logging.
    logging.root.setLevel(logging.DEBUG if args.debug else logging.INFO)

    grids = Grids.from_dataset(cfg.dataset)
    paths = expand_paths(args.paths)

    if args.test_item_num is not None:
        [path] = paths  # --test-item-num only works with one path
        arguments_in_traceback(test_item_num)(path, grids, args.test_item_num, cfg.device)
        return

    for path in paths:
        out_path = path if args.output_dir is None else args.output_dir / path.name
        arguments_in_traceback(process_file)(path, out_path, grids, cfg, cfg.device)


if __name__ == "__main__":
    main()
