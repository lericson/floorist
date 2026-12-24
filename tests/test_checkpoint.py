"""Training checkpoints round-trip through a weights-only load."""

import numpy as np
import torch
from torch import optim

from floorist import config
from floorist.g2.main import load_checkpoint, lr_factor_fn


def scheduler_state(factor):
    p = torch.nn.Parameter(torch.zeros(3))
    opt = optim.AdamW([p], lr=1e-3)
    sched = optim.lr_scheduler.LambdaLR(opt, factor)
    for _ in range(3):
        opt.step()
        sched.step()
    return opt, sched


def test_checkpoint_round_trip_weights_only(tmp_path):
    cfg = config.load(overrides=[('global.training', 'overnight')])
    opt, sched = scheduler_state(lr_factor_fn(cfg.training))
    assert all(type(lr) is float for lr in sched.get_last_lr())
    path = tmp_path / 'checkpoint.pt'
    torch.save({'optimizer': opt.state_dict(), 'scheduler': sched.state_dict(), 'step': 5}, path)
    ck = torch.load(path, weights_only=True)
    assert ck['step'] == 5


def test_old_checkpoint_with_numpy_scalars_loads(tmp_path):
    "Checkpoints from before the fix hold numpy scalars; load_checkpoint still reads them"
    opt, sched = scheduler_state(lambda step: np.float64(0.5))
    path = tmp_path / 'checkpoint.pt'
    torch.save({'optimizer': opt.state_dict(), 'scheduler': sched.state_dict(), 'step': 7}, path)
    assert load_checkpoint(path)['step'] == 7
