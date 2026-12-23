"""Golden data for the JS port of floorist.predict.visible_segments.

Usage: make_golden.py OUT.json NUM_SAMPLES [ARROW...]

For test samples spread over the given dataset files, writes the gridmap,
the expected visible segments (float32, in order) and each pipeline stage."""

import base64
import json
import sys

import numpy as np
import pyarrow as pa
import torch

from floorist import config
from floorist.g2.annotate_ms import (Grids, LocatedGrid, dedupe, order_segments,
                                     recover_all, sort_vertices, split_along)
from floorist.predict import visible_segments

out, num = sys.argv[1], int(sys.argv[2])
paths = sys.argv[3:]
cfg = config.load()
Q = cfg.dataset.Q


def stages(gridmap):
    cells = torch.as_tensor(gridmap)
    scale = np.broadcast_to(cfg.dataset.dataset_scale, (2,)).astype(np.float64)
    dice_grid = Grids.from_dataset(cfg.dataset).dice_grid
    recovered = recover_all(cells[None], torch.as_tensor(scale/2.0, dtype=torch.float32))[0]
    lg = LocatedGrid([], origin_xy=np.r_[0.0, 0.0], scale_xy=scale, scale_ij=cells.shape)
    sort_vertices(recovered)
    s = {}
    ij = lg.ij(recovered, dtype=np.int64, floor=True)
    s['march_ij'] = ij.tolist()
    recovered = dedupe(lg.xy(ij))
    s['dedupe'] = recovered.tolist()
    recovered = split_along(recovered, dice_grid)
    s['dice'] = recovered.tolist()
    recovered = split_along(recovered, recovered)
    s['self'] = recovered.tolist()
    return s


samples = []
for p in paths:
    t = pa.ipc.open_file(p).read_all()
    for i in np.linspace(0, t.num_rows - 1, num // len(paths)).astype(int):
        g = np.array(t.column('gridmap_cells')[i].as_py(), np.uint8).reshape(Q, Q)
        vis = visible_segments(g, cfg)
        ds = np.array(t.column('input_segments')[i].as_py(), np.float32).reshape(-1, 2, 2)
        assert vis.shape == ds.shape and np.array_equal(vis, ds), (p, i)
        samples.append({'source': f'{p}:{i}', 'gridmap': base64.b64encode(g.tobytes()).decode(),
                        'visible': vis.tolist(), 'stages': stages(g)})
with open(out, 'w') as f:
    json.dump({'Q': Q, 'S': cfg.dataset.S,
               'dice_grid': Grids.from_dataset(cfg.dataset).dice_grid.tolist(), 'samples': samples}, f)
print(f'{len(samples)} samples, {sum(len(s["visible"]) for s in samples)} segments -> {out}')
