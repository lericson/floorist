from __future__ import annotations

import logging
import random
from itertools import islice
from pathlib import Path
from typing import (Collection, Iterable, Iterator, Literal, MutableSequence,
                    TypeAlias, TypeVar, overload)

import numpy as np
import numpy_madvise
import torch

from .. import stats
from ..config import Config
from ..dataset import Dataset, expand_paths
from ..polylines import njit
from ..types import MODALITY_FIELDS, Batch, Example, Modality
from .jitter import jitter

log = logging.getLogger(__package__)

T = TypeVar('T')
R = TypeVar('R')


def expand_dataset_spec(spec: Iterable[str]) -> list[Path]:
    "Dataset files from .arrow files, directories of them, globs and @FILE lists"
    return expand_paths(spec)


@overload
def chunked(itable: Iterable[T], n: Literal[1]) -> Iterator[tuple[T]]: ...
@overload
def chunked(itable: Iterable[T], n: Literal[2]) -> Iterator[tuple[T, T]]: ...
@overload
def chunked(itable: Iterable[T], n: Literal[3]) -> Iterator[tuple[T, T, T]]: ...
@overload
def chunked(itable: Iterable[T], n: Literal[4]) -> Iterator[tuple[T, T, T, T]]: ...
@overload
def chunked(itable: Iterable[T], n: int) -> Iterator[tuple[T, ...]]: ...
def chunked(itable, n):
    assert 0 < n
    it = iter(itable)
    while chunk := tuple(islice(it, n)):
        yield chunk


assert list(chunked('abc', 2)) == [('a', 'b'), ('c',)]


def prefetch(it: Iterator[R], maxsize: int = 5) -> Iterator[R]:
    from queue import Queue, Empty
    from threading import Thread
    queue = Queue[R | StopIteration](maxsize=maxsize)
    def producer() -> None:
        while True:
            with stats.timed('prefetch_next()'):
                try:
                    item = next(it)
                except StopIteration as e:
                    queue.put(e)
                    break
            queue.put(item)
    def consumer() -> Iterator[R]:
        while True:
            with stats.timed('prefetch_queue_get()'):
                while t.is_alive() or not queue.empty():
                    try:
                        item = queue.get(timeout=1.0)
                    except Empty:
                        log.warn('prefetech: waiting for queue.get()')
                    else:
                        break
                else:
                    raise RuntimeError('producer thread died')
            if isinstance(item, StopIteration):
                break
            yield item
    t = Thread(target=producer, daemon=True)
    t.start()
    yield from consumer()


@(lambda f: f() or f)
def _selftest_prefetch() -> None:
    assert list(prefetch(iter(x := []))) == list(x)
    assert list(prefetch(iter(x := range(7*3)))) == list(x)


@njit
def check_within_range(arr, plus_minus):
    for v in arr:
        if not np.all(np.abs(v) < plus_minus):
            return False
    return True


class BoundsCheckError(Exception):
    pass


# A dataset and a row number in it
ExampleRef: TypeAlias = tuple[Dataset, int]


def exrefs_iter(dataset_spec: Collection[str | Path],
                *,
                modalities: Collection[Modality],
                embedding_scale) -> Iterator[ExampleRef]:

    embedding_scale = np.broadcast_to(embedding_scale, (2,))

    fields = modality_fields(modalities)

    for i, path in enumerate(sorted(dataset_spec)):

        log.info(f'[{i+1}/{len(dataset_spec)}] loading data from {path}')

        ds = Dataset(path)

        log.info(f'  {len(ds)} entries')

        if (missing := fields - set(ds.names)):
            log.error('  missing fields: %r, skipped', missing)
            continue

        if not segments_within_range(ds, modalities, embedding_scale):
            continue

        for field in fields:
            for chunk in ds.column(field).chunks:
                numpy_madvise.random(chunk.values)

        yield from ((ds, i) for i in range(len(ds)))


def segments_within_range(ds: Dataset, modalities: Collection[Modality], embedding_scale) -> bool:
    "Check that segments of *modalities* are within the embedding range, log if not"

    for modality in modalities:

        if not modality.endswith('_segments'):
            continue

        field = MODALITY_FIELDS[modality]

        for chunk in ds.column(field).chunks:

            numpy_madvise.sequential(chunk.values)

            if not check_within_range(chunk.values, embedding_scale/2.0):
                log.error('  some segments not within bounds')
                log.error(f'    {modality = }')
                log.error(f'    {field = }')
                log.error(f'    {embedding_scale = }')
                return False

    return True


def _iter(col: MutableSequence[T], *, cycle, shuffle) -> Iterator[T]:
    "Apply shuffling and cycling"
    while True:
        # Shuffle every cycle
        if shuffle:
            random.shuffle(col)
        yield from col
        if not cycle:
            break


def batch_iters_from_config(cfg: Config, *, cycle=True, shuffle=True) -> tuple[Iterator[Batch], Iterator[Batch], int]:
    "Training and validation batches, and the number of distinct validation batches"

    batch_size = cfg.training.batch_size

    def exrefs(paths):
        return exrefs_iter(expand_dataset_spec(paths),
                           modalities=cfg.model.modalities,
                           embedding_scale=cfg.dataset.embedding_scale)

    if cfg.dataset.validation_paths:
        exrefs_train    = list(exrefs(cfg.dataset.paths))
        exrefs_validate = list(exrefs(cfg.dataset.validation_paths))
    else:
        exrefs_train, exrefs_validate = split(exrefs(cfg.dataset.paths),
                                              fraction=cfg.training.validation_split,
                                              batch_size=batch_size)

    if not (exrefs_train and exrefs_validate):
        raise ValueError('too few examples in dataset.paths')

    log.info(f'Validation set: {len(exrefs_validate): 9d} examples')
    log.info(f'  Training set: {len(exrefs_train): 9d} examples')

    exrefs_train_iter     = _iter(exrefs_train,    cycle=cycle, shuffle=shuffle)
    exrefs_validate_iter  = _iter(exrefs_validate, cycle=cycle, shuffle=shuffle)

    kw = dict(batch_size=batch_size, device=cfg.device, dtype=cfg.dtype,
              fields=modality_fields(cfg.model.modalities))
    train_batches    = exrefs_to_batches_iter(exrefs_train_iter,    use_jitter=True,  **kw)
    validate_batches = exrefs_to_batches_iter(exrefs_validate_iter, use_jitter=False, **kw)

    return train_batches, validate_batches, len(exrefs_validate) // batch_size


def modality_fields(modalities: Iterable[Modality]) -> set[str]:
    return {MODALITY_FIELDS[m] for m in modalities}


def _load_example(exref: ExampleRef, *, device, dtype, fields: Collection[str] | None) -> Example[torch.Tensor]:
    ds, i = exref
    fields = MODALITY_FIELDS.values() if fields is None else fields
    item = ds.row(i, [field for field in fields if field in ds])
    for arr in item.values():
        numpy_madvise.willneed(arr)
    for arr in item.values():
        numpy_madvise.prefault(arr)
    example = Example.from_item(item).torch(device=device, dtype=dtype)
    return example


def exrefs_to_batches_iter(exrefs: Iterator[ExampleRef],
                           *,
                           batch_size: int,
                           device: torch.device,
                           dtype: torch.dtype,
                           fields: Collection[str] | None = None,
                           use_prefetch: bool = True,
                           use_jitter: bool = False) -> Iterator[Batch[torch.Tensor]]:
    "Batches of examples, with *fields* (default: all modality fields) loaded"
    examples: Iterator[Example[torch.Tensor]]
    examples = iter(_load_example(exref, device=device, dtype=dtype, fields=fields) for exref in exrefs)
    if use_prefetch:
        examples = prefetch(examples)
    if use_jitter:
        examples = iter(jitter(example, dtype=dtype) for example in examples)
    return (Batch.from_examples(chunk) for chunk in chunked(examples, batch_size))


def split(things: Iterable[T], fraction: float, batch_size: int) -> tuple[list[T], list[T]]:

    things = list(things)

    if not things:
        return [], []

    num_all = len(things)
    num_validate = int(num_all*fraction)
    # Align to batch boundary upwards
    num_validate += batch_size - (num_validate % batch_size)

    things_train    = things[num_validate:]
    things_validate = things[:num_validate]

    return things_train, things_validate
