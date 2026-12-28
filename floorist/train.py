from __future__ import annotations

import argparse
import importlib
import logging
import math
import shlex
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from os import fspath
from pathlib import Path
from time import monotonic as clock
from typing import Any, Callable, Iterable, Mapping, SupportsFloat

import numpy as np
import torch
from lisa.utils import divisible
from torch import optim
from tqdm import tqdm

from floorist.config import Config, parse_args
from lisa.types import Batch, Example
from floorist import svg
from floorist import ts
from floorist.loader import batch_iters_from_config, expand_dataset_spec
from floorist.print_module_tree import print_module_tree
from floorist.model.sample import sample
from floorist.model.tokenize import TOK_STOP
from floorist import sample_metrics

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


def sample_segments(model, batch: Batch, filename: str, cfg: Config) -> None:
    "Draw a sample for each example in *batch* and write SVGs of them"

    dataset_scale = np.broadcast_to(cfg.dataset.dataset_scale, (2,))

    sample_segments = sample(model, batch.contexts,
                             max_num_segments=getattr(cfg.model, 'max_num_segments_embed'))

    for i, (ex, samp_segs) in enumerate(zip(batch.unzip(), sample_segments)):

        # Encode/decode target segments for visualization
        segemb = model.target_segemb
        ex.target.segments = segemb.decode(segemb.sequence(ex.target.segments))
        ex.sample = Example.Modalities(segments=samp_segs)

        ex_np = ex.numpy(force=True)

        assert ex_np.target.segments is not None
        assert ex_np.sample.segments is not None
        assert ex_np.context.image is not None

        # A model without context_segments sees no visible walls: draw none.
        if ex_np.context.segments is None:
            ex_np.context.segments = np.zeros((0, 2, 2), dtype=np.float32)

        svg.write([ex_np.context.segments,
                   ex_np.target.segments,
                   ex_np.sample.segments],
                  ex_np.context.image,
                  dataset_scale,
                  filename=filename.format(i=i, ext='svg'))


def sample_gridmaps(model, batch: Batch[torch.Tensor], filename: str, cfg: Config) -> None:

    from lisa.simulate.occupancy_grid import OccupancyGrid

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


@dataclass(frozen=True)
class ModelKind:
    "How to build and sample a model of one config type (ModelConfig.type)"
    # build(model_cfg, device=..., dtype=...) -> the model, an nn.Module with
    # .loss(batch), and for segment models .logits and .encode_contexts
    build:  Callable[..., Any]
    # sample(model, batch, filename, cfg) writes samples to filename.format(i=..., ext=...)
    sample: Callable[[torch.nn.Module, Batch, str, Config], None]


def _build_floorist(cfg, *, device=None, dtype=None) -> torch.nn.Module:
    from floorist.model.model import model_from_config
    return model_from_config(cfg, device=device, dtype=dtype)


def _build_cnn(cfg, *, device=None, dtype=None) -> torch.nn.Module:
    from floorist.cnn.model import cnn_from_config
    return cnn_from_config(cfg).to(device=device, dtype=dtype)


# Model kinds by config type; other packages add theirs (flooral.train).
MODEL_KINDS: dict[str, ModelKind] = {'floorist': ModelKind(_build_floorist, sample_segments),
                                     'cnn':      ModelKind(_build_cnn, sample_gridmaps)}


def build_model(cfg: Config) -> tuple[Any, ModelKind]:
    "The model of *cfg*, on cfg.device in cfg.dtype, and its kind"
    if (kind := MODEL_KINDS.get(cfg.model.type)) is None:
        raise ValueError(f'models.{cfg.global_.model}: no model kind {cfg.model.type!r}; '
                         f'known: {", ".join(MODEL_KINDS)}')
    return kind.build(cfg.model, device=cfg.device, dtype=cfg.dtype), kind


@torch.no_grad()
def blank_grid_loss(model, batches) -> float:
    "Mean loss over *batches* with every occupancy grid blanked (all UNKNOWN)"
    nlls = []
    for batch in batches:
        image = batch.contexts.image
        batch.contexts.image = [torch.zeros_like(im) for im in image]
        try:
            nlls.append(model.loss(batch).nll.item())
        finally:
            batch.contexts.image = image
    return float(np.mean(nlls))


@torch.no_grad()
def sample_measures(model, batch: Batch, cfg: Config) -> list[dict[str, float]]:
    "floorist.sample_metrics.measure of one sample per example in *batch*"
    walls = sample(model, batch.contexts, max_num_segments=getattr(cfg.model, 'max_num_segments_embed'))
    if hasattr(model.decoder, 'reset_cache'):
        model.decoder.reset_cache()
    examples = [ex.numpy(force=True) for ex in batch.unzip()]
    return [sample_metrics.measure(w.numpy(force=True), ex.target.segments, ex.context.image,
                                   cfg.dataset.dataset_scale)
            for ex, w in zip(examples, walls)]


ROLES = ('first', 'second', 'stop')


def role_losses(losses) -> dict[str, float | None]:
    """Mean loss of the target tokens by role: a wall's first endpoint, its
    second endpoint, and STOP; None without per-token losses"""
    if not losses or losses[0].token_nll is None:
        return {f'bits_{r}': None for r in ROLES}
    nll = torch.concat([loss.token_nll for loss in losses])
    pos = torch.concat([loss.token_pos for loss in losses])
    ids = torch.concat([loss.token_ids for loss in losses])
    role = torch.where(ids == TOK_STOP, 2, pos % 2)
    return {f'bits_{r}': nll[role == k].mean().item() if bool((role == k).any()) else None
            for k, r in enumerate(ROLES)}


VAL_METRICS_FIELDS = ('step', 'lv_blank_grid', *(f'bits_{r}' for r in ROLES), *sample_metrics.FIELDS)


def write_val_metrics(step: int, model, cfg: Config, batches: list, losses: list, *, append: bool,
                      filename: str = 'val_metrics.csv') -> None:
    """Add a row of what the loss does not see to *filename*: the validation
    loss by token role (*losses* are those of *batches*), the validation loss
    with the occupancy grid blanked, and the mean sample measures of the first
    training.num_metric_batches of *batches*."""
    if 'target_segments' not in cfg.model.modalities:
        return
    roles = role_losses(losses)
    lv_blank = blank_grid_loss(model, batches) if 'context_gridmap' in cfg.model.modalities else None
    measures = [m for batch in tqdm(batches[:cfg.training.num_metric_batches], desc='val samples', leave=False)
                for m in sample_measures(model, batch, cfg)]
    means = sample_metrics.mean(measures) if measures else {}
    # Sampling runs long sequences; on MPS its cached buffers can crowd out training.
    if measures and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    vals = [step, lv_blank, *roles.values(), *(means.get(k) for k in sample_metrics.FIELDS)]
    new = not append or not Path(filename).exists()
    with open(filename, 'w' if new else 'a', encoding='utf-8') as f:
        if new:
            print(','.join(VAL_METRICS_FIELDS), file=f)
        print(','.join('' if v is None or v != v else str(v) for v in vals), file=f)


def load_prefixed(model, state: Mapping[str, torch.Tensor], prefix: str) -> None:
    """Load the weights of *model* whose names start with *prefix* from
    *state*, which must have them all, with the same shapes; leave the rest"""
    own = [k for k in model.state_dict() if k.startswith(prefix)]
    if not own:
        raise ValueError(f'the model has no weights under {prefix!r}')
    if missing := [k for k in own if k not in state]:
        raise ValueError(f'not in the file: {", ".join(missing)}')
    model.load_state_dict({k: state[k] for k in own}, strict=False)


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

    model, kind = build_model(cfg)

    if training.init_from and training.resume:
        raise ValueError('init_from and resume are mutually exclusive')

    if training.init_from:
        log.info('initializing model from %s%s', training.init_from,
                 f' ({training.init_from_prefix}*)' if training.init_from_prefix else '')
        state = torch.load(training.init_from, map_location=device)
        if training.init_from_prefix:
            load_prefixed(model, state, training.init_from_prefix)
        else:
            model.load_state_dict(state, strict=True)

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
    validate_steps   = training.validate_steps

    train_batches, validate_batches, num_batches = batch_iters_from_config(cfg)
    num_validate_batches = min(num_batches, training.num_validate_batches)
    num_sample_batches   = min(num_batches, training.num_sample_batches)

    start_time = clock()

    for step in step_iter:

        model.train()

        # | || || |_
        loss = model.loss(next(train_batches))

        (loss.nll / accumulate_steps).backward()

        if divisible(step + 1, accumulate_steps):
            if training.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), training.grad_clip)
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

        lt     = lt(loss.nll.detach().item())
        lt_ema = lt_ema(lt)
        at     = at(loss.accuracy.item())

        if divisible(step, validate_steps):
            with evaled(model):
                val_batches = [next(validate_batches) for i in range(num_validate_batches)]
                losses = [model.loss(batch) for batch in tqdm(val_batches, desc='val', leave=False)]
                lv = lv(np.mean([loss.nll.item()      for loss in losses]))
                av = av(np.mean([loss.accuracy.item() for loss in losses]))
                write_val_metrics(step, model, cfg, val_batches, losses, append=0 < step)

        if divisible(step, sample_steps):
            with evaled(model):
                for j in range(num_sample_batches):
                    filename = Path(f'output/out_{step:09d}_{j:02d}_{{i:02d}}.{{ext}}')
                    filename.parent.mkdir(exist_ok=True)
                    batch = next(validate_batches)
                    kind.sample(model, batch, fspath(filename), cfg)

        if 0 < step and divisible(step, save_steps):
            torch.save(model.state_dict(), training.model_filename)
            torch.save({'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(), 'step': step},
                       training.checkpoint_filename)

        lr = float(optimizer.param_groups[0]['lr'])

        if divisible(step, report_steps):
            # MPS keeps freed buffers cached; with sequences of varying length
            # the cache fragments until an allocation fails (seen at random
            # steps on the M1). Releasing it now and then is cheap.
            if str(device).startswith('mps'):
                torch.mps.empty_cache()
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
