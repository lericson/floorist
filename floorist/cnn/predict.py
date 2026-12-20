from __future__ import annotations

import logging
from base64 import urlsafe_b64encode
from dataclasses import dataclass
from hashlib import sha256
from itertools import count
from os import fspath
from pathlib import Path
from typing import Iterable, Mapping, Iterator

import numpy as np
import numpy_madvise
import stackarrs
import torch
from PIL import Image
from tqdm import tqdm

from .. import figcon, stats
from ..g2 import svg
from ..g2.loader import ExampleRef, exrefs_to_batches_iter
from ..g2.marching_square import march_stack
from ..lisa.located_grid import LocatedGrid
from ..lisa.occupancy_grid import OccupancyGrid
from ..polylines import dedupe
from ..types import Example

log = logging.getLogger(__package__)


@dataclass(kw_only=True, slots=True)
class Prediction(Example[torch.Tensor]):
    item_num: int
    output:   torch.Tensor
    prob:     torch.Tensor

    def diff_image(self) -> torch.Tensor:
        assert self.target.image is not None
        assert self.context.image is not None
        assert self.sample.image is not None
        r = self.target.image == 1
        g = self.sample.image == 1
        b = (self.context.image & OccupancyGrid.OCCUPIED) == 0
        return torch.stack((r, g, b), dim=-1)

    def as_images(self) -> Mapping[str, torch.Tensor]:
        assert self.sample.image is not None
        return {'probs.png': self.prob,
                'mle.png':   self.sample.image,
                'diff.png':  self.diff_image()}

    def as_item(self, model_name) -> Mapping[str, np.ndarray]:
        assert self.sample.image is not None
        assert self.sample.segments is not None
        return {f'logits_{model_name}': self.output.numpy(force=True),
                f'probs_{model_name}':  self.prob.numpy(force=True),
                f'mle_{model_name}':    self.sample.image.numpy(force=True),
                f'output_{model_name}': self.sample.segments.numpy(force=True)}


def main() -> None:

    np.set_printoptions(linewidth=200, precision=1)
    torch.set_printoptions(linewidth=200, precision=1)

    figcon.install()

    import config
    config.model_filename     = './model.pt'
    config.modality_field_map = {'target_segments':  'predict_segments',
                                 'target_gridmap':   'target_gridmap',
                                 'context_segments': 'input_segments',
                                 'context_gridmap':  'gridmap_cells'}
    config.print_timings        = False

    figcon.load()

    figcon.update_from_args(r"""
    device                  DEV  train on CUDA or CPU.
    dtype                   DT   dtype name
    image_encoder           MD   model of image encoder
    image_format            DIM  image format specification
    batch_size              NUM  batch size in examples
    out_dir                 DIR  store weights in DIR and load if possible
    print_timings           Y/N  print timings init
    dataset_spec            DS   dataset specification
    comment                 TEXT annotate this run with TEXT
    """.strip().splitlines())

    # We need all of these for both predicting and visualizing
    config.modalities = {'context_gridmap', 'context_segments',
                         'target_gridmap', 'target_segments'}

    #dtype = torch.float32

    from config import (dataset_scale, dataset_spec, device, dtype, modalities,
                        modality_field_map, model_filename, print_timings)

    dataset_scale_np = np.broadcast_to(dataset_scale, (2,))

    if isinstance(config.device, str):
        device = config.device = torch.device(device)

    if isinstance(config.dtype, str):
        dtype = config.dtype  = getattr(torch, dtype)

    if device.type == 'cuda' and print_timings:
        stats.pre_time_hooks.append(lambda: torch.cuda.synchronize())
        stats.post_time_hooks.append(lambda: torch.cuda.synchronize())

    model_bytes = Path(model_filename).read_bytes()
    model_hash = sha256(model_bytes).digest()
    model_name = 'test_' + str(urlsafe_b64encode(model_hash)[:6], 'ascii')
    del model_bytes, model_hash

    log.info('model name: %s', model_name)

    from .model import cnn_from_config
    model = cnn_from_config().to(device=device, dtype=dtype)
    model.load_state_dict(torch.load(model_filename, map_location=device))
    model.eval()

    fields = {modality_field_map[m] for m in modalities}

    for i, path in enumerate(map(Path, dataset_spec[::-1])):

        log.info(f'[{i+1}/{len(dataset_spec)}] loading data from {path}')

        index = stackarrs.load(path, fields=fields)

        for arr in index['arrays'].values():
            numpy_madvise.sequential(arr)

        if (missing := fields - set(index['fields'])):
            log.error('  missing fields: %r, skipped', missing)
            continue

        log.info(f'  {index["num_items"]} items')

        filename = path / f'output_{model_name}' / 'item_{i:09d}.{ext}'
        filename.parent.mkdir(exist_ok=True)

        items = []

        for i, pred in enumerate(_predict(index, model)):

            assert pred.item_num == i

            with stats.timed('save_images'):
                for ext, tensor in pred.as_images().items():
                    arr = (255*tensor).byte().numpy(force=True)
                    im = Image.fromarray(arr)
                    im.save(fspath(filename).format(i=i, ext=ext))

            with stats.timed('numpify'):
                ex_np = pred.numpy(force=True)

                assert ex_np.context.image is not None
                assert ex_np.context.segments is not None
                assert ex_np.target.image is not None
                assert ex_np.target.segments is not None
                assert ex_np.sample.image is not None
                assert ex_np.sample.segments is not None

            with stats.timed('svg'):
                svg.write([ex_np.context.segments,
                           ex_np.target.segments,
                           ex_np.sample.segments],
                          ex_np.context.image,
                          dataset_scale_np,
                          filename=fspath(filename).format(i=i, ext='svg'))

            with stats.timed('as_item'):
                items.append(pred.as_item(model_name=model_name))

        if print_timings:
            stats.print_summary()
            stats.clear(local=False)

        stackarrs.save(path, items, overwrite=True, save_index=False)


@torch.no_grad()
def _predict(index, model) -> Iterable[Prediction]:

    from config import batch_size, dataset_scale, image_shape, device, dtype

    dataset_scale_np = np.broadcast_to(dataset_scale, (2,))
    dataset_scale_half_th = torch.as_tensor(dataset_scale_np / 2, dtype=dtype, device=device)

    num_items = index['num_items']

    exrefs: Iterator[ExampleRef] = ((index, entry) for entry in stackarrs.iter_entries(index))

    exrefs = iter(tqdm(exrefs, unit='item', total=num_items, smoothing=0.1))

    batches = exrefs_to_batches_iter(exrefs, batch_size=batch_size, use_jitter=False)

    lg = LocatedGrid([],
                     origin_xy=np.r_[0.0, 0.0],
                     scale_xy=dataset_scale_np,
                     scale_ij=image_shape[:-1],
                     ttype=np.float32)

    next_item_num = count().__next__

    for batch in batches:

        with stats.timed('autoencode'):
            outputs = model.autoencode(batch.contexts)
            probs = torch.sigmoid(outputs)[..., 0, :, :]
            mles = 0.5 < probs

        with stats.timed('marching_squares'):
            segments, slices = march_stack((~mles).float())

        with stats.timed('cpu transfer'):
            segments *= dataset_scale_half_th
            slices    = slices.cpu()
            segments  = segments.cpu()
            starts    = slices[:, 0]
            ends      = slices[:, 1]

        with stats.timed('reprojection'):
            segments = lg.xy_(lg.ij_(np.asarray(segments), floor=True))

        for i, example in enumerate(batch.unzip()):

            with stats.timed('dedupe'):
                segs_i = segments[starts[i] : ends[i]]
                segs_i = dedupe(segs_i)

            pred = Prediction(item_num=next_item_num(),
                              target=example.target,
                              context=example.context,
                              output=outputs[i],
                              prob=probs[i])
            pred.sample.segments = torch.as_tensor(segs_i)
            pred.sample.image = mles[i]
            yield pred


if __name__ == '__main__':
    main()
