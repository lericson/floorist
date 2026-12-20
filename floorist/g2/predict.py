import argparse
import logging
from base64 import urlsafe_b64encode
from hashlib import sha256
from os import fspath
from pathlib import Path
from typing import Iterator

import numpy as np
import numpy_madvise
import stackarrs
import torch
import torch.backends.cuda
from tqdm import tqdm

from .. import stats
from ..config import Config, FlooristConfig, parse_args
from ..types import MODALITY_FIELDS, Example
from . import svg
from .loader import (BoundsCheckError, check_within_range,
                     expand_dataset_spec, exrefs_to_batches_iter)
from .sample import sample

log = logging.getLogger(__name__)


@torch.no_grad()
def main(args=None) -> None:
    np.set_printoptions(linewidth=200, precision=1)
    torch.set_printoptions(linewidth=200, precision=1)

    parser = argparse.ArgumentParser(description='Sample predictions for each item of DIRs, '
                                     'and store them as output_test_<model hash> in DIR.')
    parser.add_argument('dirs', nargs='*', metavar='DIR',
                        help='sample directories (default: dataset.paths)')
    parser.add_argument('--top-p', type=float, default=0.8, help='nucleus/top-p sampling probability')
    parser.add_argument('--print-timings', action='store_true', help='print timings')
    parser.add_argument('--suffix', default='', help='suffix for the output segments key')
    cfg, ns = parse_args(args, parser=parser)

    if not isinstance(cfg.model, FlooristConfig):
        parser.error(f'model {cfg.global_.model} is not a floorist model')

    gridmap_key = 'gridmap_cells'
    scale_key   = 'gridmap_scale'

    dataset_spec   = expand_dataset_spec(ns.dirs or cfg.dataset.paths)
    model_filename = cfg.training.model_filename
    print_timings  = ns.print_timings
    suffix         = ns.suffix

    predict_segments_key = MODALITY_FIELDS['target_segments']
    input_segments_key   = MODALITY_FIELDS['context_segments']

    device = cfg.device
    dtype  = cfg.dtype

    if device.type == 'cuda' and print_timings:
        stats.pre_time_hooks.append(lambda: torch.cuda.synchronize())
        stats.post_time_hooks.append(lambda: torch.cuda.synchronize())

    dataset_scale_np = np.broadcast_to(cfg.dataset.dataset_scale, (2,))
    embedding_scale_np = np.broadcast_to(cfg.dataset.embedding_scale, (2,))

    model_bytes = Path(model_filename).read_bytes()
    model_hash = sha256(model_bytes).digest()
    model_name = 'test_' + str(urlsafe_b64encode(model_hash)[:6], 'ascii') + suffix
    del model_bytes, model_hash

    log.info('model name: %s', model_name)

    from .model import model_from_config
    model = model_from_config(cfg.model, max_batch_size=cfg.training.batch_size,
                              device=device, dtype=dtype)
    model.load_state_dict(torch.load(model_filename, map_location=device), strict=True)
    model.eval()

    fields = {gridmap_key, scale_key, input_segments_key, predict_segments_key}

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

        try:
            for segs_key in (input_segments_key, predict_segments_key):
                if not check_within_range(index['arrays'][segs_key], embedding_scale_np/2.0):
                    log.error('  some segments not within bounds')
                    log.error(f'    {segs_key = }')
                    log.error(f'    {embedding_scale_np = }')
                    raise BoundsCheckError
        except BoundsCheckError:
            continue

        items: list[dict[str, np.ndarray]] = []

        for i, pred in enumerate(_predict(index, model, cfg, top_p=ns.top_p)):

            assert pred.context.segments is not None
            assert pred.target.segments is not None
            assert pred.sample.segments is not None
            assert pred.context.image is not None

            svg.write([pred.context.segments,
                       pred.target.segments,
                       pred.sample.segments],
                      pred.context.image,
                      dataset_scale_np,
                      filename=fspath(filename).format(i=i, ext='svg'))

            assert pred.sample.segments is not None
            items.append({f'output_{model_name}': pred.sample.segments})

        if print_timings:
            stats.print_summary()
            stats.clear(local=False)

        stackarrs.save(path, items, overwrite=True, save_index=False)


@torch.no_grad()
def _predict(index, model, cfg: Config, *, top_p) -> Iterator[Example[np.ndarray]]:

    assert isinstance(cfg.model, FlooristConfig)
    batch_size = cfg.training.batch_size
    max_num_segments_embed = cfg.model.max_num_segments_embed

    num_items = index['num_items']
    num_batches = (num_items + batch_size - 1) // batch_size

    exrefs = ((index, entry) for entry in stackarrs.iter_entries(index))

    batches = exrefs_to_batches_iter(exrefs, batch_size=batch_size, device=cfg.device, dtype=cfg.dtype)

    batches = iter(tqdm(batches, unit='item', total=num_batches, unit_scale=batch_size, smoothing=0.1))

    segemb = model.target_segemb

    for batch in batches:

        segments = sample(model, batch.contexts, top_p=top_p,
                          max_num_segments=max_num_segments_embed)

        for i, example in enumerate(batch.unzip()):
            # Encode/decode target segments for visualization
            example.target.segments = segemb.decode(segemb.sequence(example.target.segments))
            example.sample.segments = segments[i]
            yield example.numpy(force=True)


if __name__ == "__main__":
    main()
