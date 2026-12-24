from __future__ import annotations

import argparse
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
import torch
from PIL import Image
from tqdm import tqdm

from floorist.config import CNNConfig, Config, parse_args
from lisa.dataset import Dataset, sidecar_dir, write_sidecar
from floorist.g2 import svg
from floorist.g2.loader import ExampleRef, expand_dataset_spec, exrefs_to_batches_iter
from lisa.annotate.marching_squares import march_stack
from lisa.simulate.located_grid import LocatedGrid
from lisa.simulate.occupancy_grid import OccupancyGrid
from polylines import dedupe
from lisa.types import MODALITY_FIELDS, Example, Modality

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

    parser = argparse.ArgumentParser(description='Predict gridmaps for each item of PATHs, '
                                     'and store them as columns *_test_<model hash> in a '
                                     'sidecar test_<model hash> of each dataset file.')
    parser.add_argument('dirs', nargs='*', metavar='PATH',
                        help='dataset files, directories or globs (default: dataset.paths)')
    cfg, ns = parse_args(parser=parser)

    if not isinstance(cfg.model, CNNConfig):
        parser.error(f'model {cfg.global_.model} is not a cnn model')

    # We need all of these for both predicting and visualizing
    modalities: set[Modality] = {'context_gridmap', 'context_segments',
                                 'target_gridmap', 'target_segments'}

    dataset_spec   = expand_dataset_spec(ns.dirs or cfg.dataset.paths)
    model_filename = cfg.training.model_filename

    dataset_scale_np = np.broadcast_to(cfg.dataset.dataset_scale, (2,))

    device = cfg.device
    dtype  = cfg.dtype

    model_bytes = Path(model_filename).read_bytes()
    model_hash = sha256(model_bytes).digest()
    model_name = 'test_' + str(urlsafe_b64encode(model_hash)[:6], 'ascii')
    del model_bytes, model_hash

    log.info('model name: %s', model_name)

    from floorist.cnn.model import cnn_from_config
    model = cnn_from_config(cfg.model).to(device=device, dtype=dtype)
    model.load_state_dict(torch.load(model_filename, map_location=device))
    model.eval()

    fields = {MODALITY_FIELDS[m] for m in modalities}

    for i, path in enumerate(map(Path, dataset_spec[::-1])):

        log.info(f'[{i+1}/{len(dataset_spec)}] loading data from {path}')

        ds = Dataset(path)

        if (missing := fields - set(ds.names)):
            log.error('  missing fields: %r, skipped', missing)
            continue

        for field in fields:
            for chunk in ds.column(field).chunks:
                numpy_madvise.sequential(chunk.values)

        log.info(f'  {len(ds)} items')

        filename = sidecar_dir(path) / f'output_{model_name}' / 'item_{i:09d}.{ext}'
        filename.parent.mkdir(parents=True, exist_ok=True)

        items = []

        for i, pred in enumerate(_predict(ds, model, cfg, fields=fields)):

            assert pred.item_num == i

            for ext, tensor in pred.as_images().items():
                arr = (255*tensor).byte().numpy(force=True)
                im = Image.fromarray(arr)
                im.save(fspath(filename).format(i=i, ext=ext))

            ex_np = pred.numpy(force=True)

            assert ex_np.context.image is not None
            assert ex_np.context.segments is not None
            assert ex_np.target.image is not None
            assert ex_np.target.segments is not None
            assert ex_np.sample.image is not None
            assert ex_np.sample.segments is not None

            svg.write([ex_np.context.segments,
                       ex_np.target.segments,
                       ex_np.sample.segments],
                      ex_np.context.image,
                      dataset_scale_np,
                      filename=fspath(filename).format(i=i, ext='svg'))

            items.append(pred.as_item(model_name=model_name))

        columns = {k: [item[k] for item in items] for k in items[0]} if items else {}
        if columns:
            log.info('  writing %s', write_sidecar(path, model_name, columns, overwrite=True))


@torch.no_grad()
def _predict(ds: Dataset, model, cfg: Config, *, fields) -> Iterable[Prediction]:

    batch_size  = cfg.training.batch_size
    image_shape = cfg.dataset.image_shape
    device      = cfg.device
    dtype       = cfg.dtype

    dataset_scale_np = np.broadcast_to(cfg.dataset.dataset_scale, (2,))
    dataset_scale_half_th = torch.as_tensor(dataset_scale_np / 2, dtype=dtype, device=device)

    num_items = len(ds)

    exrefs: Iterator[ExampleRef] = ((ds, i) for i in range(num_items))

    exrefs = iter(tqdm(exrefs, unit='item', total=num_items, smoothing=0.1))

    batches = exrefs_to_batches_iter(exrefs, batch_size=batch_size, device=device, dtype=dtype,
                                     fields=fields, use_jitter=False)

    lg = LocatedGrid([],
                     origin_xy=np.r_[0.0, 0.0],
                     scale_xy=dataset_scale_np,
                     scale_ij=image_shape[:-1],
                     ttype=np.float32)

    next_item_num = count().__next__

    for batch in batches:

        outputs = model.autoencode(batch.contexts)
        probs = torch.sigmoid(outputs)[..., 0, :, :]
        mles = 0.5 < probs

        segments, slices = march_stack((~mles).float())

        segments *= dataset_scale_half_th
        slices    = slices.cpu()
        segments  = segments.cpu()
        starts    = slices[:, 0]
        ends      = slices[:, 1]

        segments = lg.xy_(lg.ij_(np.asarray(segments), floor=True))

        for i, example in enumerate(batch.unzip()):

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
