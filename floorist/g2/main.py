from __future__ import annotations

import argparse
import importlib
import logging
import math
import shlex
import sys
from contextlib import contextmanager
from os import fspath
from pathlib import Path
from time import monotonic as clock
from typing import Iterable, Mapping, SupportsFloat

import numpy as np
import torch
from floorist import stats
from floorist.utils import divisible
from torch import optim
from tqdm import tqdm

from ..config import CNNConfig, FlooristConfig, parse_args
from ..types import Batch, Example, Modality
from . import svg, ts
from .loader import batch_iters_from_config, expand_dataset_spec
from .print_module_tree import print_module_tree
from .sample import sample

log = logging.getLogger(__package__)


@contextmanager
def evaled(self, *, no_grad=True):
    was_training = self.training
    self.train(False)
    if no_grad:
        with torch.no_grad():
            yield
    else:
        yield
    self.train(was_training)


def test_time_travel(x, f):
    with torch.no_grad():
        failed = False
        x0 = x.clone()
        y0 = f(x0)
        n = len(y0)
        for j in [1, 3, 5, 10]:
            x1 = x.clone()
            x1 = x1[:j]
            y1 = f(x1)
            print(x0.shape, y0.shape)
            print(x1.shape, y1.shape)
            x_same = True
            for i in range(n):
                x_same = x_same and (torch.allclose(x0[i], x1[i]) if i < min(len(x0), len(x1)) else (len(x0) == len(x1)))
                y_same = torch.allclose(y0[i],  y1[i])
                if x_same and not y_same:
                    failed = True
                print(i, x_same, y_same)
                print(torch.stack((y0[i], y1[i])))
        if failed:
            print('time travel test failed')
            raise SystemExit


def _sample_segments(model, batch: Batch, filename: str, *, dataset_scale, max_num_segments) -> None:

    dataset_scale = np.broadcast_to(dataset_scale, (2,))

    sample_segments = sample(model, batch.contexts,
                             max_num_segments=max_num_segments)

    for i, (ex, samp_segs) in enumerate(zip(batch.unzip(), sample_segments)):

        # Encode/decode target segments for visualization
        segemb = model.target_segemb
        ex.target.segments = segemb.decode(segemb.sequence(ex.target.segments))
        ex.sample = Example.Modalities(segments=samp_segs)

        ex_np = ex.numpy(force=True)

        assert ex_np.context.segments is not None
        assert ex_np.target.segments is not None
        assert ex_np.sample.segments is not None
        assert ex_np.context.image is not None

        svg.write([ex_np.context.segments,
                   ex_np.target.segments,
                   ex_np.sample.segments],
                  ex_np.context.image,
                  dataset_scale,
                  filename=filename.format(i=i, ext='svg'))


def _sample_gridmaps(model, batch: Batch[torch.Tensor], filename: str) -> None:

    from ..lisa.occupancy_grid import OccupancyGrid

    outputs = model.autoencode(batch.contexts)
    probs = torch.sigmoid(outputs)[..., 0, :, :]
    mle = 0.5 < probs

    for i in range(len(probs)):
        from PIL import Image
        diff_chs = (batch.targets.image[i] == 1,
                    mle[i] == 1,
                    (batch.contexts.image[i] & OccupancyGrid.OCCUPIED) == 0)
        images = {'probs.png': probs[i],
                  #'loss.png': loss[i],
                  #'ctx.png': 
                  'mle.png': mle[i],
                  'diff.png': torch.stack(diff_chs, dim=-1)}
        for ext, tensor in images.items():
            arr = (255*tensor).byte().detach().cpu().numpy()
            im = Image.fromarray(arr)
            im.save(filename.format(i=i, ext=ext))


def lr_factor_fn(training):
    "Learning rate factor as a function of the optimizer step"
    total = max(1, training.training_steps // training.accumulate_steps)
    def factor(step: int) -> float:
        warmup = min(1.0, (step + 1)/training.warmup_steps) if training.warmup_steps else 1.0
        if training.lr_schedule == 'constant':
            return warmup
        elif training.lr_schedule == 'cosine':
            progress = min(1.0, step/total)
            m = training.min_lr_ratio
            # A Python float: the scheduler keeps it in its state, and
            # torch.load(weights_only=True) refuses numpy scalars.
            return warmup*(m + (1 - m)*0.5*(1 + math.cos(math.pi*progress)))
        raise ValueError(training.lr_schedule)
    return factor


def load_checkpoint(filename, *, map_location=None) -> dict:
    """A training checkpoint. Checkpoints saved before lr_factor_fn returned
    Python floats hold numpy scalars in the scheduler state, which a weights-only
    load accepts only when allowed explicitly."""
    # numpy.core.multiarray.scalar (numpy._core in numpy 2), missing from numpy's stubs.
    scalar = getattr(importlib.import_module('numpy.core.multiarray'), 'scalar')
    numpy_scalars = [scalar, np.dtype, type(np.dtype(np.float64))]
    with torch.serialization.safe_globals(numpy_scalars):
        return torch.load(filename, map_location=map_location, weights_only=True)


def main(args=None) -> None:

    np.set_printoptions(linewidth=200, precision=1)
    torch.set_printoptions(linewidth=200, precision=1)

    parser = argparse.ArgumentParser(description='Train a model. Writes config.toml, '
                                     'loss.csv, model.pt and output/ in the current directory.')
    parser.add_argument('dirs', nargs='*', metavar='PATH',
                        help='dataset files, directories or globs (default: dataset.paths)')
    cfg, ns = parse_args(args, parser=parser)

    paths = expand_dataset_spec(ns.dirs or cfg.dataset.paths)
    cfg   = cfg.replace(dataset={'paths': list(map(str, paths))})

    header = f'Resolved config of {shlex.join(sys.argv)}\nRerun with --config=config.toml'
    cfg.save('config.toml', header=header)
    print(cfg.dumps(header=header))

    training = cfg.training
    device   = cfg.device
    dtype    = cfg.dtype

    lt     = ts.TS()
    at     = ts.TS()
    lt_ema = ts.EMA(alpha=training.ema_alpha)
    lv     = ts.TS()
    av     = ts.TS()

    # Timings are only meaningful if the device has finished its work.
    if device.type in ('cuda', 'mps') and training.timings_steps:
        sync = torch.cuda.synchronize if device.type == 'cuda' else torch.mps.synchronize
        stats.pre_time_hooks.append(sync)
        stats.post_time_hooks.append(sync)

    target_modality: Modality
    if isinstance(cfg.model, FlooristConfig):
        from .model import model_from_config
        target_modality = 'target_segments'
        model = model_from_config(cfg.model, device=device, dtype=dtype)
    elif isinstance(cfg.model, CNNConfig):
        from ..cnn.model import cnn_from_config
        target_modality = 'target_gridmap'
        model = cnn_from_config(cfg.model).to(device=device, dtype=dtype)
    else:
        raise ValueError(cfg.model)

    if training.init_from and training.resume:
        raise ValueError('init_from and resume are mutually exclusive')

    if training.init_from:
        log.info('initializing model from %s', training.init_from)
        model.load_state_dict(torch.load(training.init_from, map_location=device), strict=True)

    if training.dump_parameters:
        print_module_tree(model, max_depth=30)

    if training.detect_anomalies:
        log.warning('autograd anomaly detection enabled')

    torch.autograd.set_detect_anomaly(training.detect_anomalies)

    optimizer = optim.AdamW(model.parameters(), lr=training.learning_rate)
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_factor_fn(training))

    start_step = training.start_step

    if training.resume:
        log.info('resuming from %s and %s', training.model_filename, training.checkpoint_filename)
        model.load_state_dict(torch.load(training.model_filename, map_location=device), strict=True)
        checkpoint = load_checkpoint(training.checkpoint_filename, map_location=device)
        optimizer.load_state_dict(checkpoint['optimizer'])
        if 'scheduler' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler'])
        start_step = checkpoint['step'] + 1

    step_iter: Iterable[int]
    step_iter = range(start_step, training.training_steps)
    step_iter = tqdm(step_iter, unit='batch', initial=start_step, total=training.training_steps)

    accumulate_steps = training.accumulate_steps
    report_steps     = training.report_steps
    sample_steps     = training.sample_steps
    save_steps       = training.save_steps
    timings_steps    = training.timings_steps
    validate_steps   = training.validate_steps

    train_batches, validate_batches, num_batches = batch_iters_from_config(cfg)
    num_validate_batches = min(num_batches, training.num_validate_batches)
    num_sample_batches   = min(num_batches, training.num_sample_batches)

    start_time = clock()

    for step in step_iter:

        model.train()

        with stats.timed('forward pass'):
            # | || || |_
            loss = model.loss(next(train_batches))

        with stats.timed('backward pass'):
            (loss.nll / accumulate_steps).backward()

        if divisible(step + 1, accumulate_steps):
            with stats.timed('optimizer step'):
                if training.grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), training.grad_clip)
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()

        lt     = lt(loss.nll.detach().item())
        lt_ema = lt_ema(lt)
        at     = at(loss.accuracy.item())

        if divisible(step, validate_steps):
            with evaled(model), stats.timed('validation'):
                losses = [model.loss(next(validate_batches))
                          for i in tqdm(range(num_validate_batches), desc='val', leave=False)]
                lv = lv(np.mean([loss.nll.item()      for loss in losses]))
                av = av(np.mean([loss.accuracy.item() for loss in losses]))

        if divisible(step, sample_steps):
            with evaled(model), stats.timed('sampling'):
                for j in range(num_sample_batches):
                    filename = Path(f'output/out_{step:09d}_{j:02d}_{{i:02d}}.{{ext}}')
                    filename.parent.mkdir(exist_ok=True)
                    batch = next(validate_batches)
                    if target_modality == 'target_segments' and isinstance(cfg.model, FlooristConfig):
                        _sample_segments(model, batch, filename=fspath(filename),
                                         dataset_scale=cfg.dataset.dataset_scale,
                                         max_num_segments=cfg.model.max_num_segments_embed)
                    elif target_modality == 'target_gridmap':
                        _sample_gridmaps(model, batch, filename=fspath(filename))

        if 0 < step and divisible(step, save_steps):
            torch.save(model.state_dict(), training.model_filename)
            torch.save({'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(), 'step': step},
                       training.checkpoint_filename)

        lr = float(optimizer.param_groups[0]['lr'])

        if divisible(step, timings_steps):
            stats.print_summary()
            stats.clear(local=False)

        if divisible(step, report_steps):
            dt = clock() - start_time
            with open('loss.csv', 'a' if 0 < step else 'w', encoding='utf-8') as f:
                vals: tuple[int | float | None, ...]
                vals = (step, lt.get(), lt_ema.get(), lv.get(), lr, at.get(), av.get(), dt)
                print(','.join(str(v) if v is not None else '' for v in vals), file=f)

        if hasattr(step_iter, 'set_postfix'):
            kws: dict[str, str | float] = {}
            inputs: Mapping[str, SupportsFloat]
            inputs = dict(lt=lt_ema, lv=lv, lr=lr, at=at, av=av)
            for k, v in inputs.items():
                try:
                    kws[k] = float(v)
                except Exception:
                    kws[k] = 'error'
            step_iter.set_postfix(kws)

    # Save the final weights too, not only every save_steps.
    if save_steps:
        torch.save(model.state_dict(), training.model_filename)
        torch.save({'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(), 'step': step},
                   training.checkpoint_filename)


if __name__ == "__main__":
    main()
