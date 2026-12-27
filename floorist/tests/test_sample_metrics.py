"""Sample measures: free-space share, precision and recall."""

import numpy as np
import pytest

from floorist.sample_metrics import measure, mean, wall_points
from lisa.simulate.occupancy_grid import OccupancyGrid

Q, S = 121, 15.0          # cells, metres: one cell is S/(Q - 1) = 0.125 m


def grid_with_free_left_half():
    grid = np.full((Q, Q), OccupancyGrid.UNKNOWN, dtype=np.uint8)
    grid[:, :Q//2 - 2] = OccupancyGrid.FREE
    return grid


def test_wall_points_spacing():
    pts = wall_points([[[0, 0], [1, 0]]], 0.1)
    assert pts[0].tolist() == [0, 0] and pts[-1].tolist() == [1, 0]
    assert np.max(np.diff(pts[:, 0])) <= 0.1 + 1e-9


def test_identical_walls_are_perfect():
    walls = np.array([[[-3.0, -2.0], [3.0, -2.0]], [[1.0, -4.0], [1.0, 4.0]]])
    m = measure(walls, walls, np.zeros((Q, Q), np.uint8), S)
    assert m['precision'] == 1.0 and m['recall'] == 1.0
    assert m['walls'] == m['target_walls'] == 2


def test_far_walls_score_zero():
    m = measure([[[-6.0, -6.0], [-6.0, -4.0]]], [[[6.0, 4.0], [6.0, 6.0]]], np.zeros((Q, Q), np.uint8), S)
    assert m['precision'] == 0.0 and m['recall'] == 0.0


def test_recall_counts_missed_walls():
    target = np.array([[[-5.0, -5.0], [-5.0, 5.0]], [[5.0, -5.0], [5.0, 5.0]]])
    m = measure(target[:1], target, np.zeros((Q, Q), np.uint8), S)
    assert m['precision'] == 1.0
    assert m['recall'] == pytest.approx(0.5, abs=0.02)


def test_free_share_follows_the_grid():
    # Half the grid is free. A short wall in one corner and its mirror image
    # in the opposite corner lie in opposite halves, whichever axis is which.
    grid = grid_with_free_left_half()
    wall = np.array([[[-6.0, -6.0], [-5.0, -6.0]]])
    shares = [measure(w, w, grid, S)['free'] for w in (wall, -wall)]
    assert sorted(shares) == [0.0, 1.0]
    assert measure(wall, wall, np.full((Q, Q), OccupancyGrid.FREE, np.uint8), S)['free'] == 1.0


def test_mean_ignores_nan():
    m = mean([dict(free=np.nan, free_target=0.0, precision=1.0, recall=0.5, walls=2.0, target_walls=4.0),
              dict(free=0.5, free_target=0.0, precision=0.0, recall=0.5, walls=0.0, target_walls=4.0)])
    assert m['free'] == 0.5 and m['precision'] == 0.5
