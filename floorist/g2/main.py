from __future__ import annotations

import logging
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

from .. import figcon
from ..types import Batch, Example, Modality
from . import svg, ts
from .loader import batch_iters_from_config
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


def _sample_segments(model, batch: Batch, filename: str) -> None:

    import config

    dataset_scale = np.broadcast_to(config.dataset_scale, (2,))

    sample_segments = sample(model, batch.contexts,
                             max_num_segments=config.max_num_segments_embed)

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
    #from torch.nn import functional as F
    #target_images = torch.stack(batch.targets.image)[..., None, :, :].float()
    #loss = F.binary_cross_entropy_with_logits(outputs, target_images, reduction='none')[..., 0, :, :]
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


def main() -> None:

    np.set_printoptions(linewidth=200, precision=1)
    torch.set_printoptions(linewidth=200, precision=1)

    figcon.load()

    figcon.update_from_args(r"""
    device                  DEV  train on CUDA or CPU.
    dtype                   DT   dtype name
    image_encoder           MD   model of image encoder
    embed_dim               NUM  embedding size
    validation_split        PCT  training/validation split percentage \in [0, 1]
    image_format            DIM  image format specification
    batch_size              NUM  batch size in examples
    learning_rate           ETA  gradient step size
    training_steps          STEP number of training steps until termination
    start_step              STEP step to start from (for plotting)
    sample_steps            STEP sample network every N steps
    report_steps            STEP write loss CSV row every N steps
    validate_steps          STEP run validation set every N steps
    save_steps              STEP save model every N steps
    out_dir                 DIR  store weights in DIR and load if possible
    dataset_spec            DS   dataset specification
    timings_steps           STEP print execution times
    detect_anomalies        Y/N  torch gradient anomaly detection
    dump_parameters         Y/N  dump parameters and their sizes
    re_zero                 Y/N  use rezero for transformer decoder and mlp mixer
    load                    Y/N  load state dict from ./model.pt
    comment                 TEXT annotate this run with TEXT
    """.strip().splitlines())

    figcon.dump(save_file='config_dump.py')

    #dtype = torch.float32

    import config
    from config import (accumulate_steps, device, dtype, ema_alpha,
                        learning_rate, modalities, num_sample_batches,
                        num_validate_batches, report_steps, sample_steps,
                        save_steps, start_step, timings_steps, training_steps,
                        validate_steps)

    target_modalities: set[Modality] = set(modalities) & {'target_segments', 'target_gridmap'}
    assert len(target_modalities) == 1
    target_modality = next(iter(target_modalities))
    del target_modalities

    if isinstance(config.device, str):
        device = config.device = torch.device(device)

    if isinstance(config.dtype, str):
        dtype = config.dtype  = getattr(torch, dtype)

    lt     = ts.TS()
    at     = ts.TS()
    lt_ema = ts.EMA(alpha=ema_alpha)
    lv     = ts.TS()
    av     = ts.TS()

    if device.type == 'cuda' and timings_steps:
        stats.pre_time_hooks.append(lambda: torch.cuda.synchronize())
        stats.post_time_hooks.append(lambda: torch.cuda.synchronize())

    if target_modality == 'target_segments':
        from .model import model_from_config
        model = model_from_config()
    elif target_modality == 'target_gridmap':
        from ..cnn.model import cnn_from_config
        model = cnn_from_config().to(device=device, dtype=dtype)
    else:
        raise ValueError(target_modality)

    if config.load:
        model.load_state_dict(torch.load(config.model_filename, map_location=device), strict=False)

    if config.dump_parameters:
        print_module_tree(model, max_depth=30)

    if config.detect_anomalies:
        log.warning('autograd anomaly detection enabled')

    torch.autograd.set_detect_anomaly(config.detect_anomalies)

    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    #optimizer = optim.Adam(model.parameters(), lr=learning_rate, amsgrad=True)
    #scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.8, patience=1000)

    step_iter: Iterable[int]
    step_iter = range(start_step, training_steps)
    step_iter = tqdm(step_iter, unit='batch', initial=start_step, total=training_steps)

    assert not report_steps or divisible(validate_steps, report_steps)

    #torch.backends.cuda.matmul.allow_tf32 = True
    #torch.backends.cudnn.benchmark = True
    #torch.backends.cudnn.allow_tf32 = True

    train_batches, validate_batches = batch_iters_from_config()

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
                optimizer.step()
                optimizer.zero_grad()

        lt     = lt(loss.nll.detach().item())
        lt_ema = lt_ema(lt)
        at     = at(loss.accuracy.item())

        if divisible(step, validate_steps):
            with evaled(model), stats.timed('validation'):
                losses = [model.loss(next(validate_batches))
                          for i in tqdm(range(num_validate_batches), desc='val', leave=False)]
                lv = lv(np.mean([loss.nll.item()      for loss in losses]))
                av = av(np.mean([loss.accuracy.item() for loss in losses]))
                #scheduler.step(float(lv))

        if divisible(step, sample_steps):
            with evaled(model), stats.timed('sampling'):
                for j in range(num_sample_batches):
                    filename = Path(f'output/out_{step:09d}_{j:02d}_{{i:02d}}.{{ext}}')
                    filename.parent.mkdir(exist_ok=True)
                    batch = next(validate_batches)
                    if target_modality == 'target_segments':
                        _sample_segments(model, batch, filename=fspath(filename))
                    elif target_modality == 'target_gridmap':
                        _sample_gridmaps(model, batch, filename=fspath(filename))

        if 0 < step and divisible(step, save_steps):
            torch.save(model.state_dict(), config.model_filename)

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


if __name__ == "__main__":
    main()
