from typing import cast

import numpy as np

from polylines import rasterize_segs
from polylines import njit
from lisa.simulate.located_grid import LocatedGrid


def dilate2d(grid: np.ndarray, *, func=np.add) -> np.ndarray:
    out = grid.copy()
    out[1:, :] = out[:-1, :] = func(grid[:-1, :], grid[1:, :])
    out[:, 1:] = out[:, :-1] = func(grid[:, :-1], grid[:, 1:])
    return out


def render_segs(segs: LocatedGrid) -> LocatedGrid:
    im    = rasterize_segs(segs, (*segs.scale_ij, 1))
    im    = im.view(type(segs))
    im.__array_finalize__(segs)
    ogrid = np.squeeze(im) < 0.5
    ogrid = dilate2d(ogrid, func=np.bitwise_or)
    ogrid = dilate2d(ogrid, func=np.bitwise_or)
    return cast(LocatedGrid, ogrid.astype(np.float32))  # squeeze, copy and astype keep the subclass


@njit
def _wave_prop(grid, di=1.0, dj=1.0, truncate_dist=np.inf, copy=False):
    rows, cols = grid.shape
    diag = np.sqrt(di**2 + dj**2)
    adj = ((-1, -1, diag),
           (-1,  0,   di),
           (-1, +1, diag),
           ( 0, -1,   dj),
           ( 0, +1,   dj),
           (+1, -1, diag),
           (+1,  0,   di),
           (+1, +1, diag))
    grid_out = grid
    if copy:
        grid_out = grid_out.copy()
    n_update = 0
    for row in range(rows):
        for col in range(cols):
            dmin = np.inf
            for dr, dc, dist in adj:
                row_ = row + dr
                col_ = col + dc
                if not ((0 <= row_ < rows) and (0 <= col_ < cols)):
                    continue
                d = grid[row_, col_]
                if d == 0:
                    continue
                d += dist
                if d < dmin:
                    dmin = d
            if not np.isinf(dmin):
                dnew = min(dmin, truncate_dist)
                dold = grid[row, col]
                if dnew < dold or dold == 0:
                    grid_out[row, col] = dnew
                    n_update += diag < np.abs(dnew - dold)
    return n_update, grid_out


def distance_grid(wall_segs: LocatedGrid, *, truncate_dist=np.inf):
    "Compute distance grid from occupancy grid"
    grid = render_segs(wall_segs)
    h, w = grid.shape
    scale_x, scale_y = grid.scale_xy
    di, dj = np.linalg.norm(grid.dxy, axis=0)
    for i in range(np.sum(grid.shape)):
        n_update, grid = _wave_prop(grid, di=di, dj=dj, truncate_dist=truncate_dist)
        if n_update == 0:
            grid = grid.view(type(wall_segs))
            grid.__array_finalize__(wall_segs)
            return grid

    raise ValueError('ran out of steps')
