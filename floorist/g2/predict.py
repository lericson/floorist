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

from .. import figcon, stats
from ..types import Example
from . import svg
from .loader import (BoundsCheckError, check_within_range,
                     exrefs_to_batches_iter)
from .sample import sample

log = logging.getLogger(__name__)


@torch.no_grad()
def main(args=None) -> None:
    np.set_printoptions(linewidth=200, precision=1)
    torch.set_printoptions(linewidth=200, precision=1)

    figcon.install()

    import config

    gridmap_key = 'gridmap_cells'
    scale_key   = 'gridmap_scale'

    config.model_filename     = './model.pt'
    config.modalities         = {'context_segments', 'context_gridmap', 'target_segments'}
    config.modality_field_map = {'target_segments':  'predict_segments',
                                 'target_gridmap':   'target_gridmap',
                                 'context_segments': 'input_segments',
                                 'context_gridmap':  'gridmap_cells'}
    config.print_timings        = False
    config.top_p                = 0.8
    config.suffix               = ''

    figcon.autoload()

    figcon.update_from_args(r"""
    device                  DEV  train on CUDA or CPU.
    dtype                   DT   dtype name
    image_encoder           M    model of image encoder
    embed_dim               N    embedding size
    validation_split        PCT  training/validation split percentage \in [0, 1]
    image_format            DIM  image format specification
    batch_size              N    batch size in examples
    learning_rate           ETA  gradient step size
    dataset_spec            DS   dataset specification
    re_zero                 Y/N  use rezero for transformer decoder and mlp mixer
    top_p                   PERC Nucleus/top-p sampling percentage
    print_timings           Y/N  print timings init
    suffix                  TEXT Suffix for the output segments key
    comment                 TEXT annotate this run with TEXT
    """.strip().splitlines(), args=args)

    from config import (dataset_scale, dataset_spec, device, dtype,
                        embedding_scale, modality_field_map, model_filename,
                        print_timings, suffix)

    opts: dict[str, object]
    for opts in [config.trafo_layer_opts, config.mlp_mixer_opts, config.vit_opts]:  # type: ignore
        opts['dropout'] = 0.0

    predict_segments_key = modality_field_map['target_segments']
    input_segments_key   = modality_field_map['context_segments']

    if isinstance(config.device, str):
        device = config.device = torch.device(device)

    if isinstance(config.dtype, str):
        dtype = config.dtype  = getattr(torch, dtype)

    if device.type == 'cuda' and print_timings:
        stats.pre_time_hooks.append(lambda: torch.cuda.synchronize())
        stats.post_time_hooks.append(lambda: torch.cuda.synchronize())

    dataset_scale_np = np.broadcast_to(dataset_scale, (2,))
    embedding_scale_np = np.broadcast_to(embedding_scale, (2,))

    model_bytes = Path(model_filename).read_bytes()
    model_hash = sha256(model_bytes).digest()
    model_name = 'test_' + str(urlsafe_b64encode(model_hash)[:6], 'ascii') + suffix
    del model_bytes, model_hash

    log.info('model name: %s', model_name)

    from .model import model_from_config
    model = model_from_config()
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

        for i, pred in enumerate(_predict(index, model)):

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
def _predict(index, model) -> Iterator[Example[np.ndarray]]:

    from config import batch_size, max_num_segments_embed, top_p

    num_items = index['num_items']
    num_batches = (num_items + batch_size - 1) // batch_size

    exrefs = ((index, entry) for entry in stackarrs.iter_entries(index))

    batches = exrefs_to_batches_iter(exrefs, batch_size=batch_size)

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
