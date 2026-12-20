from __future__ import annotations

import errno
import logging
import random
from itertools import islice
from pathlib import Path
from typing import (Collection, Iterable, Iterator, Literal, Mapping,
                    MutableSequence, TypeAlias, TypeVar, overload)

import numpy as np
import numpy_madvise
import stackarrs
import torch

from .. import stats
from ..polylines import njit
from ..types import Batch, Example, Modality
from .jitter import jitter

log = logging.getLogger(__package__)

T = TypeVar('T')
R = TypeVar('R')


def expand_dataset_spec(spec: Iterable[str]) -> list[Path]:
    result = []
    for thing in spec:
        if thing.startswith('@'):
            pathstrs = Path(thing[1:]).read_text().splitlines()
        else:
            pathstrs = [thing]
        for path in map(Path, pathstrs):
            if not path.exists():
                raise FileNotFoundError(errno.ENOENT, path)
            elif not path.is_dir():
                raise NotADirectoryError(errno.ENOTDIR, path)
            result.append(path)
    return result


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


def _insert_default_modality_arrays(index: stackarrs.Index):
    "Save zero arrays for unused modalities"

    from config import image_shape, modality_field_map

    defaults: Mapping[Modality, np.ndarray]
    defaults = {'context_segments': np.zeros((1, 2, 2), dtype=np.float64),
                'target_segments':  np.zeros((1, 2, 2), dtype=np.float64),
                'context_gridmap':  np.zeros((1, *image_shape), dtype=np.uint8),
                'target_gridmap':   np.zeros((1, *image_shape), dtype=np.uint8)}

    slices = np.full((index['num_items'], 2), (0, 1), dtype=np.unsignedinteger)

    for modality, stackarr in defaults.items():

        field = modality_field_map[modality]

        if not index.field_exists(field):
            index['fields'][field] = {'slices': slices}
            index['arrays'][field] = stackarr
            #index.save_stackarr(field=field,
            #                    stackarr=stackarr,
            #                    slices=slices)


ExampleRef: TypeAlias = tuple[stackarrs.Index, stackarrs.Entry]


def exrefs_iter(dataset_spec: Collection[str]) -> Iterator[ExampleRef]:
    import config
    from config import modalities, modality_field_map

    embedding_scale = np.broadcast_to(config.embedding_scale,  (2,))

    fields = {modality_field_map[m] for m in modalities}

    for i, path in enumerate(sorted(dataset_spec)):

        log.info(f'[{i+1}/{len(dataset_spec)}] loading data from {path}')

        index = stackarrs.load(path, fields=fields)

        log.info(f'  {index["num_items"]} entries')

        if (missing := fields - set(index['fields'])):
            log.error('  missing fields: %r, skipped', missing)
            continue

        #index = stackarrs.load(path, fields=fields)

        #_insert_default_modality_arrays(index)

        try:

            for modality in modalities:

                if not modality.endswith('_segments'):
                    continue

                field = modality_field_map[modality]

                numpy_madvise.sequential(index['arrays'][field])

                if not check_within_range(index['arrays'][field], embedding_scale/2.0):
                    log.error('  some segments not within bounds')
                    log.error(f'    {modality = }')
                    log.error(f'    {field = }')
                    log.error(f'    {embedding_scale = }')
                    raise BoundsCheckError

        except BoundsCheckError:
            continue

        for arr in index['arrays'].values():
            numpy_madvise.random(arr)

        yield from ((index, entry) for entry in stackarrs.iter_entries(index))


def _iter(col: MutableSequence[T], *, cycle, shuffle) -> Iterator[T]:
    "Apply shuffling and cycling"
    while True:
        # Shuffle every cycle
        if shuffle:
            random.shuffle(col)
        yield from col
        if not cycle:
            break


def batch_iters_from_config(*, cycle=True, shuffle=True) -> tuple[Iterator[Batch], Iterator[Batch]]:

    import config
    from config import batch_size, dataset_spec, validation_split

    exrefs_train, exrefs_validate = split(exrefs_iter(dataset_spec),
                                          fraction=validation_split,
                                          batch_size=batch_size)

    if not (exrefs_train and exrefs_validate):
        raise ValueError('too few examples given in config.dataspet_spec')

    log.info(f'Validation set: {len(exrefs_validate): 9d} examples')
    log.info(f'  Training set: {len(exrefs_train): 9d} examples')

    config.num_validate_batches = min(len(exrefs_validate) // batch_size, config.num_validate_batches)
    config.num_sample_batches   = min(len(exrefs_validate) // batch_size, config.num_sample_batches)

    exrefs_train_iter     = _iter(exrefs_train,    cycle=cycle, shuffle=shuffle)
    exrefs_validate_iter  = _iter(exrefs_validate, cycle=cycle, shuffle=shuffle)

    train_batches    = exrefs_to_batches_iter(exrefs_train_iter,    batch_size=batch_size, use_jitter=True)
    validate_batches = exrefs_to_batches_iter(exrefs_validate_iter, batch_size=batch_size, use_jitter=False)

    return train_batches, validate_batches


def _load_example(exref: ExampleRef) -> Example[torch.Tensor]:
    from config import device, dtype
    item = stackarrs.entry_item(*exref)
    for arr in item.values():
        numpy_madvise.willneed(arr)
    for arr in item.values():
        numpy_madvise.prefault(arr)
    example = Example.from_item(item).torch(device=device, dtype=dtype)
    return example


def exrefs_to_batches_iter(exrefs: Iterator[ExampleRef],
                           *,
                           batch_size: int,
                           use_prefetch: bool = True,
                           use_jitter: bool = False) -> Iterator[Batch[torch.Tensor]]:
    from config import dtype
    examples: Iterator[Example[torch.Tensor]]
    examples = iter(_load_example(exref) for exref in exrefs)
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
