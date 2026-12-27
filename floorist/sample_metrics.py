"""How good are sampled walls? Measures that the loss does not see.

free       share of the sampled wall length lying in cells the robot saw as
           free (walls through observed free space)
precision  share of the sampled wall length within *tol* of a true wall
recall     share of the true wall length within *tol* of a sampled wall

Walls are (N, 2, 2) arrays of endpoints in metres, centred on the grid, as
the datasets' segments; grid is the (Q, Q) OccupancyGrid of the context and
scale the side of the square it covers (cfg.dataset.dataset_scale).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from lisa.simulate.located_grid import LocatedGrid
from lisa.simulate.occupancy_grid import OccupancyGrid

FIELDS = ('free', 'free_target', 'precision', 'recall', 'walls', 'target_walls')


def wall_points(walls, step: float) -> np.ndarray:
    "Points at most *step* apart along each of *walls*, endpoints included"
    out = [np.zeros((0, 2))]
    for p0, p1 in np.asarray(walls, dtype=np.float64).reshape(-1, 2, 2):
        n = max(1, int(np.ceil(np.linalg.norm(p1 - p0)/step)))
        out.append(p0 + (p1 - p0)*np.linspace(0, 1, n + 1)[:, None])
    return np.concatenate(out)


def measure(walls, target, grid, scale, *, tol_cells: float = 2.0) -> dict[str, float]:
    "The measures of one sample against its target; NaN where undefined"
    grid = np.asarray(grid)
    scale = np.broadcast_to(np.asarray(scale, dtype=np.float64), (2,))
    cell = scale[0]/(grid.shape[0] - 1)
    lg = LocatedGrid([], origin_xy=np.r_[0.0, 0.0], scale_xy=scale, scale_ij=grid.shape)

    def free(pts):
        if not len(pts):
            return np.nan
        ij = lg.ij(pts, dtype=np.int64, floor=True, clamp=True)
        return float(np.mean(grid[ij[:, 0], ij[:, 1]] == OccupancyGrid.FREE))

    ps, pt = wall_points(walls, cell/4), wall_points(target, cell/4)
    tol = tol_cells*cell
    both = len(ps) and len(pt)
    return dict(free=free(ps), free_target=free(pt),
                precision=float(np.mean(cKDTree(pt).query(ps)[0] <= tol)) if both else np.nan,
                recall=float(np.mean(cKDTree(ps).query(pt)[0] <= tol)) if both else np.nan,
                walls=float(len(np.asarray(walls).reshape(-1, 2, 2))),
                target_walls=float(len(np.asarray(target).reshape(-1, 2, 2))))


def mean(measures: list[dict[str, float]]) -> dict[str, float]:
    "Field-wise mean over samples, ignoring NaN"
    return {k: float(np.nanmean([m[k] for m in measures])) if measures else np.nan for k in FIELDS}
