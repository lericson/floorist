"""Predict unseen walls from an occupancy grid, without tokens or batches.

    from floorist.hub import from_pretrained
    from floorist.predict import predict
    model, cfg = from_pretrained('lericson/floorist')
    [walls] = predict(model, cfg, gridmap)

gridmap is a (Q, Q) array of floorist.lisa.occupancy_grid.OccupancyGrid codes
(UNKNOWN, FREE, OCCUPIED, WINDOW), Q = cfg.dataset.Q, covering an S×S metre
square (S = cfg.dataset.S) centred on the robot, laid out like the datasets'
gridmap_cells. Segments are (N, 2, 2) arrays of endpoints in metres, in the
same frame as the datasets' input_segments and predict_segments: the origin
at the centre of the grid.
"""

from __future__ import annotations

import numpy as np
import torch

from .config import Config
from .types import Batch, Example


def visible_segments(gridmap, cfg: Config) -> np.ndarray:
    "The wall segments visible in *gridmap*, as the model expects them (nearest first)"
    from .g2.annotate_ms import (Grids, LocatedGrid, dedupe, order_segments,
                                 recover_all, sort_vertices, split_along)
    cells = torch.as_tensor(np.asarray(gridmap, dtype=np.uint8))
    scale = np.broadcast_to(cfg.dataset.dataset_scale, (2,)).astype(np.float64)
    dice_grid = Grids.from_dataset(cfg.dataset).dice_grid
    recovered = recover_all(cells[None], torch.as_tensor(scale/2.0, dtype=torch.float32))[0]
    lg = LocatedGrid([], origin_xy=np.r_[0.0, 0.0], scale_xy=scale, scale_ij=cells.shape)
    sort_vertices(recovered)
    recovered = lg.xy(lg.ij(recovered, dtype=np.int64, floor=True))
    recovered = dedupe(recovered)
    recovered = split_along(recovered, dice_grid)
    recovered = split_along(recovered, recovered)
    return np.asarray(order_segments(recovered, order='distance'), dtype=np.float32)


@torch.no_grad()
def predict(model, cfg: Config, gridmap, segments=None, *, num_samples: int = 1,
            top_p: float = 0.8, temp: float | None = None,
            max_num_segments: int | None = None) -> list[np.ndarray]:
    """*num_samples* sampled sets of unseen wall segments for one occupancy
    grid. *segments* are the visible walls, computed from *gridmap* if None."""
    from .g2.sample import sample
    device = next(model.parameters()).device
    if segments is None:
        segments = visible_segments(gridmap, cfg)
    image = torch.as_tensor(np.asarray(gridmap, dtype=np.uint8), device=device)
    segments = torch.as_tensor(np.asarray(segments, dtype=np.float32), device=device)
    ex = Example(context=Example.Modalities(image=image, segments=segments,
                                            sequence=torch.empty(0, device=device)))
    batch = Batch[torch.Tensor].from_examples([ex]*num_samples)
    walls = sample(model, batch.contexts, top_p=top_p, temp=temp, max_num_segments=max_num_segments)
    return [w.cpu().numpy() for w in walls]
