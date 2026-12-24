"""floorist.predict on a synthetic occupancy grid."""

import numpy as np

from lisa.simulate.occupancy_grid import OccupancyGrid
from floorist.predict import predict, visible_segments
from .test_decoder import tiny_model


def room_grid(Q=121):
    "A 41×41-cell room around the centre, the rest unknown"
    g = np.full((Q, Q), OccupancyGrid.UNKNOWN, np.uint8)
    c = Q//2
    g[c-20:c+21, c-20:c+21] = OccupancyGrid.FREE
    g[c-20, c-20:c+21] = g[c+20, c-20:c+21] = OccupancyGrid.OCCUPIED
    g[c-20:c+21, c-20] = g[c-20:c+21, c+20] = OccupancyGrid.OCCUPIED
    return g


def test_visible_segments_are_the_room():
    _, cfg = tiny_model('floorist')
    segs = visible_segments(room_grid(), cfg)
    assert segs.ndim == 3 and segs.shape[1:] == (2, 2) and len(segs) > 0
    # The room is 40 cells of 15/120 m across, centred on the robot.
    assert np.allclose(np.abs(segs).max(), 20*cfg.dataset.S/(cfg.dataset.Q - 1), atol=0.2)


def test_predict_shapes():
    m, cfg = tiny_model('floorist')
    walls = predict(m, cfg, room_grid(), num_samples=2, max_num_segments=5)
    assert len(walls) == 2
    for w in walls:
        assert w.ndim == 3 and w.shape[1:] == (2, 2) and len(w) <= 5
