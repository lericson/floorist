"""Evaluate loss and accuracy of a model on every example in PATHs.

Reports loss in bits per token and the accuracy of the maximum likelihood
token, as in Table II of the paper. No jitter, no shuffling.
"""

import argparse
import logging

import numpy as np
import torch
from tqdm import tqdm

from ..config import FlooristConfig, parse_args
from .loader import (expand_dataset_spec, exrefs_iter, exrefs_to_batches_iter,
                     modality_fields)

log = logging.getLogger(__name__)


@torch.no_grad()
def main(args=None) -> None:

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('dirs', nargs='*', metavar='PATH',
                        help='dataset files, directories or globs (default: dataset.paths)')
    parser.add_argument('--every', type=int, default=1, metavar='N',
                        help='evaluate every Nth example, spread evenly over PATHs')
    parser.add_argument('--max-examples', type=int, default=None,
                        help='stop after this many examples')
    cfg, ns = parse_args(args, parser=parser)

    if not isinstance(cfg.model, FlooristConfig):
        parser.error(f'model {cfg.global_.model} is not a floorist model')

    from .model import model_from_config
    model = model_from_config(cfg.model, max_batch_size=cfg.training.batch_size,
                              device=cfg.device, dtype=cfg.dtype)
    model.load_state_dict(torch.load(cfg.training.model_filename, map_location=cfg.device), strict=True)
    model.eval()

    dataset_spec = expand_dataset_spec(ns.dirs or cfg.dataset.paths)
    exrefs = list(exrefs_iter(dataset_spec,
                              modalities=cfg.model.modalities,
                              embedding_scale=cfg.dataset.embedding_scale))
    exrefs = exrefs[::ns.every]
    if ns.max_examples is not None:
        exrefs = exrefs[:ns.max_examples]

    batches = exrefs_to_batches_iter(iter(exrefs),
                                     batch_size=cfg.training.batch_size,
                                     device=cfg.device, dtype=cfg.dtype,
                                     fields=modality_fields(cfg.model.modalities))

    # Token-weighted sums, and per-batch means as the training loop reports.
    nll_sum = acc_sum = 0.0
    num_tokens = 0
    batch_nlls, batch_accs = [], []

    num_batches = -(-len(exrefs) // cfg.training.batch_size)
    for batch in (pbar := tqdm(batches, total=num_batches, desc='eval')):
        loss = model.loss(batch)
        n = sum(len(seq) - 1 for seq in batch.targets.sequence)
        nll, acc = loss.nll.item(), loss.accuracy.item()
        nll_sum    += n*nll
        acc_sum    += n*acc
        num_tokens += n
        batch_nlls.append(nll)
        batch_accs.append(acc)
        pbar.set_postfix(loss=nll_sum/num_tokens, acc=acc_sum/num_tokens)

    print(f'examples:          {len(exrefs)}')
    print(f'tokens:            {num_tokens}')
    print(f'loss (bits/token): {nll_sum/num_tokens:.4f}')
    print(f'accuracy (%):      {100*acc_sum/num_tokens:.2f}')
    print(f'mean of batch losses:     {np.mean(batch_nlls):.4f}')
    print(f'mean of batch accuracies: {100*np.mean(batch_accs):.2f}')


if __name__ == "__main__":
    main()
