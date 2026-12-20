"""Stacked arrays

Stores dicts of numpy arrays in a directory by stacking the arrays along each
key dimension and allows fast memory-mapped access to the stacked arrays.

In other words, multiple numpy arrays are stacked into one big array, the
"stackarr". This allows the individual arrays to have different numbers of rows
(i.e., "ragged"). The start and stop indices for each individual array as it is
stacked are saved in index file, which is itself also a NumPy array. Both
arrays are mmaped into memory.

If your arrays are all the same shape, you may want to insert a leading unit
dimension (i.e., arr[np.newaxis]) so that the arrays are stacked along that
dimension instead of whatever the rows are in your array. This has no
performance impact either way.

Some terminology:

    stackarr, stacked array: the on-disk array, named for its field, and
                             consists of stacked individual arrays

    array, individual array: one of the constituent arrays of the stacked array

    slice array: indices for each individual array into a stacked array

    index: a directory of stacked arrays, slice arrays, and an index.json

    items: a set of stacked arrays created from a set of items, each item is a
           map of field keys to an individual array

    item number: the sequence number of the item, needed to find the item
                 slices in the slice arrays that produce the individual arrays
                 from the stacked arrays

    entry: slices for each field that reconstructs some item

    slice: start and stop index pair

    field: a stacked array with a field name (i.e., dict key)

"""


from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Set
from os import PathLike
from pathlib import Path
try:
    from typing import NotRequired
except ImportError:
    from typing import Optional as NotRequired
from typing import (Any, Collection, Iterable, Literal, Mapping,
                    Sequence, TypeAlias, TypedDict, TypeVar, overload)

import numpy as np
from numpy import typing as npt

Item:     TypeAlias  = dict[str, np.ndarray]
ItemLike: TypeAlias  = Mapping[str, npt.ArrayLike]
Keys:     TypeAlias  = Collection[str]

OffsetDType: TypeAlias = np.dtype[np.unsignedinteger]
SliceArray:  TypeAlias = np.ndarray[Any, OffsetDType]
OffsetArray: TypeAlias = np.ndarray[Any, OffsetDType]

Entry = Mapping[str, SliceArray]

log = logging.getLogger('stackarrs')

index_filename = 'index.json'
index_version  = (2, 0, 0)


class Field(TypedDict, total=False):
    slices: SliceArray
    starts: OffsetArray
    ends:   OffsetArray


class IndexDict(TypedDict):
    version:   tuple[int, int, int]
    arrays:    dict[str, np.ndarray]
    fields:    dict[str, Field]
    masks:     dict[str, np.ndarray[Any, np.dtype[np.bool_]]]
    num_items: NotRequired[int]
    #entries:   NotRequired[Sequence[Entry]]


# Why is Index not a subclass of IndexDict? Because IndexDict is a TypedDict,
# and it CANNOT have type annotated attributes. Any such annotations are
# interpreted as dictionary keys.
class Index(dict):

    __slots__ = ['_dirpath']

    _dirpath: Path

    @overload
    def __getitem__(self, key: Literal['version']) -> tuple[int, int, int]: ...
    @overload
    def __getitem__(self, key: Literal['arrays']) -> dict[str, np.ndarray]: ...
    @overload
    def __getitem__(self, key: Literal['fields']) -> dict[str, Field]: ...
    @overload
    def __getitem__(self, key: Literal['masks']) -> dict[str, np.ndarray]: ...
    @overload
    def __getitem__(self, key: Literal['num_items']) -> int: ...
    #@overload
    #def __getitem__(self, key: Literal['entries']) -> Sequence[Entry]: ...
    def __getitem__(self, key):
        return super().__getitem__(key)

    @property
    def dirpath(self) -> Path:
        return self._dirpath

    @property
    def index_path(self):
        return self.dirpath / index_filename

    def __str__(self):
        return f'<stackarrs.Index dict-like dirpath={self.dirpath!r}, num_items={self.get("num_items")}>'

    def __repr__(self):
        return str(self)

    def field_array_path(self, field):
        return self.dirpath / f'{field}.npy'

    def field_slices_path(self, field):
        return self.dirpath / f'{field}.slices.npy'

    def field_exists(self, field):
        return (self.field_array_path(field).exists() and self.field_slices_path(field).exists())

    def set_items(self, items) -> None:
        items = list(items)
        keys = sorted({k for d in items for k in d})
        for k in sorted(keys):
            insert_field(self, k, [d[k] for d in items])

    IndexT = TypeVar('IndexT', bound='Index')

    @classmethod
    def empty(cls: type[IndexT]) -> IndexT:
        return cls({'version': index_version,
                    'arrays': {},
                    'fields': {},
                    'masks': {}})

    @classmethod
    def from_items(cls: type[IndexT], items: Iterable[ItemLike]) -> IndexT:
        self = cls.empty()
        self.set_items(items)
        return self

    @classmethod
    def from_path(cls: type[IndexT], dirpath: str | PathLike[str]) -> IndexT:
        self = cls.empty()
        self._dirpath = Path(dirpath)
        return self

    def save_stackarr(self,
                      *,
                      field: str,
                      stackarr: npt.ArrayLike,
                      slices: npt.ArrayLike,
                      overwrite: bool = False,
                      make_dirs: bool = True) -> None:
        save_stackarr(self.dirpath, field=field, stackarr=stackarr,
                      slices=slices, overwrite=overwrite, make_dirs=make_dirs)

    def save_field(self, *,
                   field: str,
                   arrays: Iterable[npt.ArrayLike],
                   overwrite: bool = False,
                   make_dirs: bool = True) -> None:
        save_field(self.dirpath, field=field, arrays=arrays,
                   overwrite=overwrite, make_dirs=make_dirs)


IndexLike: TypeAlias = Index | IndexDict


def _save_npy(path: str | PathLike[str], arr: npt.ArrayLike) -> None:
    "Save atomically, so existing mmaps of *path* keep the old file."
    path = Path(path)
    tmp_path = path.with_name(f'.{path.name}.tmp')
    with open(tmp_path, 'wb') as f:
        np.save(f, arr)
    os.replace(tmp_path, path)


def save_stackarr(dirpath: str | PathLike[str],
                  *,
                  field: str,
                  stackarr: npt.ArrayLike,
                  slices: npt.ArrayLike,
                  overwrite: bool = False,
                  make_dirs: bool = True) -> None:

    slices = np.asarray(slices)
    assert slices.shape[1:] == (2,)

    index = Index.from_path(dirpath)

    if not overwrite and index.field_array_path(field).exists():
        raise FileExistsError('field array file already exists')

    if not overwrite and index.field_slices_path(field).exists():
        raise FileExistsError('field slices file already exists')

    if make_dirs:
        index.dirpath.mkdir(exist_ok=True, parents=True)

    _save_npy(index.field_array_path(field), stackarr)
    _save_npy(index.field_slices_path(field), slices)


def save_field(dirpath: str | PathLike[str],
               *,
               field: str,
               arrays: Iterable[npt.ArrayLike],
               overwrite: bool = False,
               make_dirs: bool = True) -> None:
    stackarr, slices = _stack_arrays(arrays)
    save_stackarr(dirpath,
                  field=field,
                  stackarr=stackarr,
                  slices=slices,
                  overwrite=overwrite,
                  make_dirs=make_dirs)


def save(dirpath: str | PathLike[str],
         items: Sequence[ItemLike], *,
         overwrite: bool = False,
         make_dirs: bool = True,
         save_index: bool = True) -> None:

    index = Index.from_path(dirpath)
    index.set_items(items)

    if not overwrite and index.index_path.exists():
        raise FileExistsError('index file already exists')

    if make_dirs:
        index.dirpath.mkdir(exist_ok=True, parents=True)

    for k, stackarr in index['arrays'].items():
        _save_npy(index.field_array_path(k), stackarr)

    for k, field in index['fields'].items():
        if 'slices' in field:
            _save_npy(index.field_slices_path(k), field['slices'])

    if save_index:
        with open(index.index_path, 'w') as f:
            json.dump(_index_simple(index), f, indent=2)


def _index_simple(index: IndexLike) -> dict[str, object]:

    index_dict: dict[str, Any] = dict(index)
    del index

    for k, field in index_dict['fields'].items():

        if 'slices' in field:
            del field['slices']
            for k in 'starts', 'ends':
                if k in field:
                    del field[k]
        else:
            for k in 'starts', 'ends':
                if k in field and hasattr(field[k], 'tolist'):
                    field[k] = field[k].tolist()

    if 'arrays' in index_dict:
        del index_dict['arrays']

    return index_dict


def _stack_arrays(arrlikes: Iterable[npt.ArrayLike]) -> tuple[np.ndarray, SliceArray]:
    arrs = [np.atleast_1d(v) for v in arrlikes]
    dtype_shapes = [(arr.dtype, arr.shape) for arr in arrs]
    lengths = [shape[0] for dtype, shape in dtype_shapes]
    ends = np.cumsum(lengths)
    starts = ends - lengths
    assert len(s := {(dtype, shape[1:]) for dtype, shape in dtype_shapes}) == 1, s
    dtype, shape = dtype_shapes[0]

    stackarr = np.concatenate(arrs)
    assert stackarr.shape == (ends[-1], *shape[1:])
    assert stackarr.dtype == dtype

    slices = np.stack([starts, ends], axis=-1)

    return stackarr, slices


def _read_npy_header(filepath: str | PathLike[str]) -> tuple[object, object, np.dtype]:
    from numpy.lib.format import _read_array_header, read_magic  # type: ignore
    with open(filepath, 'rb') as fp:
        version = read_magic(fp)
        shape, fortran_order, dtype = _read_array_header(fp, version)
        return shape, fortran_order, dtype


def _iter_discovered_fields(dirpath: Path) -> Iterable[str]:
    # Use *.slices.npy so we only discover "new-style" fields.
    for slices_fn in dirpath.glob('*.slices.npy'):
        field_name = slices_fn.with_name(slices_fn.stem).stem
        array_fn = slices_fn.with_name(field_name + '.npy')
        if array_fn.exists():
            yield field_name


def load_index(dirpath: str | PathLike[str], *,
               fields: Keys | None = None,
               discover_fields: bool = True) -> Index:

    index = Index.from_path(dirpath)

    with open(index.index_path, 'r') as f:
        index.update(json.load(f))

    index.setdefault('masks', {})

    index_fields = set(index['fields'])
    discovered_fields = set(_iter_discovered_fields(index.dirpath)) if discover_fields else set()
    all_fields = index_fields | discovered_fields
    fields  = all_fields if fields is None else set(fields)
    fields &= all_fields

    index['fields'] = {k: {} for k in sorted(fields)}

    return index


def load(dirpath: str | PathLike[str], *,
         fields: Set[str] | None = None,
         discover_fields: bool = True) -> Index:

    index = load_index(dirpath, fields=fields, discover_fields=discover_fields)

    _load_arrays(index)
    _inflate_fields(index)

    return index


def _load_arrays(index: Index) -> None:
    arrays = {}
    for k in sorted(index['fields']):
        array_filepath = index.field_array_path(k)
        shape, fortran_order, dtype = _read_npy_header(array_filepath)
        if dtype.hasobject:
            arrays[k] = np.load(array_filepath, allow_pickle=True)
        else:
            arrays[k] = np.load(array_filepath, mmap_mode='r')
    index['arrays'] = arrays


def _inflate_fields(index: IndexLike) -> None:

    keys = sorted(index['fields'])
    fields = [index['fields'][k] for k in keys]

    for key, field in zip(keys, fields):
        _inflate_field(index, key, field)

    nums_items = {len(field['slices']) for field in fields}
    assert len(nums_items) <= 1, {k: len(f['slices']) for k, f in zip(keys, fields)}
    num_items = next(iter(nums_items)) if nums_items else 0
    index['num_items'] = num_items


def _inflate_field(index: IndexLike, key: str, field: Field) -> Field:
    if 'starts' not in field:
        if 'slices' not in field:
            if not isinstance(index, Index):
                raise ValueError('index must be Index')
            slices = np.load(index.field_slices_path(key), mmap_mode='r')
            field['slices'] = slices
        assert field['slices'].shape[1:] == (2,)
        field['starts'] = field['slices'][:, 0]
        field['ends']   = field['slices'][:, 1]
    elif 'starts' in field and 'ends' in field:
        field['starts'] = np.array(field['starts'])
        field['ends']   = np.array(field['ends'])
        field['slices'] = np.stack((field['starts'], field['ends']), axis=-1)
    else:
        raise RuntimeError('field is neither old nor new style')
    return field


def insert_field(index: IndexLike, field: str, arrays: Iterable[npt.ArrayLike]) -> None:
    assert field not in index['fields']
    stackarr, slices = _stack_arrays(arrays)
    index['arrays'][field] = stackarr
    index['fields'][field] = {'slices': slices}


def nth_entry(index: IndexLike, n: int, keys: Keys | None = None) -> Entry:
    fields = index['fields']
    keys = sorted(fields.keys()) if keys is None else keys
    return {k: fields[k]['slices'][n] for k in keys}


def iter_entries(index: IndexLike, *, keys: Keys | None = None) -> Iterable[Entry]:
    keys = sorted(index['fields'].keys()) if keys is None else keys
    slices = {k: index['fields'][k]['slices'] for k in keys}
    return ({k: slices[k][i] for k in keys} for i in np.arange(index['num_items']))


def has_field(dirpath: str | PathLike[str], field: str) -> bool:
    return Index.from_path(dirpath).field_exists(field)


def _entry_key(index: IndexLike, entry: Entry, key: str) -> np.ndarray:
    array = index['arrays'][key]
    starts, ends = entry[key]
    rv = array[starts:ends]
    if key in index['masks']:
        mask = index['masks'][key]
        rv = rv[mask[starts:ends]]
    return rv


def entry_item(index: IndexLike, entry: Entry) -> Item:
    return {k: _entry_key(index, entry, key=k) for k in entry}


def nth_item(index: IndexLike, n: int, *, keys: Keys | None = None) -> Item:
    return entry_item(index, nth_entry(index, n, keys=keys))


def iter_items(index: IndexLike, *, keys: Keys | None = None) -> Iterable[Item]:
    return (entry_item(index, entry) for entry in iter_entries(index, keys=keys))


def items(index: IndexLike, *, keys: Keys | None = None) -> Sequence[Item]:
    return list(iter_items(index, keys=keys))


def iter_arrays(index: IndexLike, key: str) -> Iterable[np.ndarray]:
    stackarr = index['arrays'][key]
    return (stackarr[slice_] for slice_ in index['fields'][key]['slices'])


def arrays(index: IndexLike, key: str) -> list[np.ndarray]:
    return list(iter_arrays(index, key))


def item_lengths(index: IndexLike, key: str) -> np.ndarray:
    "Array item lengths"
    field = index['fields'][key]
    arr: SliceArray = field['slices']
    lens = np.diff(arr, axis=-1)
    return lens


def iter_item_ranges(index: IndexLike, key: str) -> Iterable[np.ndarray]:
    "Iterator over np.arange(lens[i]) of item lengths lens[i] for 0 <= i < N"
    return map(np.arange, item_lengths(index, key))


def item_ranges(index: IndexLike, key: str) -> list[np.ndarray]:
    return list(iter_item_ranges(index, key))


def chunked_subindexes(index: IndexLike, *, num_items_chunk: int) -> Iterable[IndexLike]:
    entries    = list(iter_entries(index))
    num_items  = index['num_items']
    num_chunks = (num_items - 1) // num_items_chunk + 1

    chunk_starts = np.arange(num_chunks) * num_items_chunk
    chunk_ends   = chunk_starts + num_items_chunk
    chunk_ends   = chunk_ends.clip(max=num_items)

    for chunk_start, chunk_end in zip(chunk_starts, chunk_ends):

        chunk_entries = entries[chunk_start:chunk_end]
        fields_start  = {k: chunk_entries[0][k][0] for k in index['fields']}
        fields_end    = {k: chunk_entries[-1][k][1] for k in index['fields']}

        sub_arrays = {k: stackarr[fields_start[k]:fields_end[k]]
                      for k, stackarr in index['arrays'].items()}

        sub_masks  = {k: mask[fields_start[k]:fields_end[k]]
                      for k, mask in index['masks'].items()}

        sub_fields = {k: Field({'slices': f['slices'][chunk_start:chunk_end] - fields_start[k]})
                      for k, f in index['fields'].items()}

        sub_index = IndexDict({'version': index_version,
                               'fields': sub_fields,
                               'arrays': sub_arrays,
                               'masks': sub_masks})

        _inflate_fields(sub_index)

        yield sub_index

    if 0 < num_items:
        assert chunk_end == num_items


@(lambda f: f())
def _selftest() -> None:
    # Number of items
    N = 20
    # Number of rows for each item
    L = 5
    # Dimension of each row
    M = 10
    data = np.arange(N)
    data = np.broadcast_to(data.reshape(-1, 1, 1), (N, L, M))
    items = [{'data': row} for row in data]
    index = Index.from_items(items)
    _inflate_fields(index)
    nic = 0
    i = 0
    for j, d in enumerate(iter_items(index)):
        assert d['data'].shape == (L, M)
        assert i*nic + j == d['data'].flat[0]
    for nic in 1, 2, 3:
        for i, subindex in enumerate(chunked_subindexes(index, num_items_chunk=nic)):
            for j, d in enumerate(iter_items(subindex)):
                assert d['data'].shape == (L, M)
                assert i*nic + j == d['data'].flat[0]


def human_size(n) -> str:
    if n == 1:
        return '1 byte'
    elif n < 1024:
        return f'{n:.0f} bytes'
    unit, unit_iter = 'bytes', iter('KiB MiB GiB TiB PiB EiB'.split())
    while 1024 <= n:
        n /= 1024.0
        unit = next(unit_iter)
    return f'{n:.2f} {unit}'


@(lambda f: f())
def _selftest2() -> None:
    assert human_size(1) == '1 byte'
    assert human_size(512) == '512 bytes'
    assert human_size(1024) == '1.00 KiB'
    assert human_size(1024**2) == '1.00 MiB'


_ap = argparse.ArgumentParser()
_ap_sub = _ap.add_subparsers(dest='command', required=True)
_ap.add_argument('--debug', '-d', default=False, action='store_true')

_ap_show    = _ap_sub.add_parser('show')
_ap_show.add_argument('dirs', nargs='+', type=Path, help='Stackarrs directories to show')
_ap_show.add_argument('--field', '-f', action='append', dest='fields',
                      default=None, help='Stackarrs fields to show')

_ap_lens    = _ap_sub.add_parser('item-lengths')
_ap_lens.add_argument('dirs', nargs='+', type=Path, help='Stackarrs directories to process')
_ap_lens.add_argument('--reduce', '-r', default='none', choices='min max sum'.split(), help='Reduction function over lengths')

_ap_mv    = _ap_sub.add_parser('rename-field')
_ap_mv.add_argument('dirs', nargs='+', type=Path, help='Stackarrs directories to rename')
_ap_mv.add_argument('--no-progress', action='store_false', dest='progress',
                    default=True, help='Do not show progress')
_ap_mv.add_argument('--dry-run', '-n', action='store_true', help='Do not rename')
_ap_mv.add_argument('--quiet', '-q', action='store_false', dest='verbose',
                    default=True, help='Do not print')
_ap_mv.add_argument('--direct', '-D', action='store_false',
                    dest='check_first', default=True, help='Do not load and check '
                    'conditions before renaming, run directly')
_ap_mv.add_argument('--no-old-must-exist', '-e', action='store_false',
                    dest='old_must_exist', default=True, help='Exit if old '
                    'field does not exist in any stackarrs directory')
_ap_mv.add_argument('--no-new-must-not-exist', '-E', action='store_false',
                    dest='new_must_not_exist', default=True, help='Exit if new'
                    ' field already exists in any stackarrs directory')
_ap_mv.add_argument('--old', '-s', metavar='SRC', required=True, help='Old field name')
_ap_mv.add_argument('--new', '-d', metavar='DST', required=True, help='New field name')

_ap_chtp    = _ap_sub.add_parser('change-field-type')
_ap_chtp.add_argument('dirs', nargs='+', type=Path, help='Stackarrs directories to change field type in')
_ap_chtp.add_argument('--no-progress', action='store_false', dest='progress',
                      default=True, help='Do not show progress')
_ap_chtp.add_argument('--field', '-f', metavar='FIELD', required=True, help='Field name')
_ap_chtp.add_argument('--new-dtype', '-t', metavar='TYPE', required=True, help='New dtype')


def main() -> None:
    import logcolor  # type: ignore
    args = _ap.parse_args()
    debug = args.__dict__.pop('debug')
    command = args.__dict__.pop('command')
    logcolor.basic_config(level=logging.DEBUG if debug else logging.INFO)

    if command == 'show':
        show(**args.__dict__)
    elif command == 'item-lengths':
        print_item_lengths(**args.__dict__)
    elif command == 'rename-field':
        rename_field(args)
    elif command == 'change-field-type':
        change_field_type(**args.__dict__)
    else:
        _ap.error('subcommand')


def show(dirs, *, fields=None) -> None:
    total_n = 0
    total_items = 0
    for dirpath in dirs:
        print(dirpath)
        index = load(dirpath, fields=fields)
        for k, stackarr in index['arrays'].items():
            print(f'  {stackarr.dtype} {k}[{"][".join(map(str, stackarr.shape))}] ({human_size(stackarr.nbytes)})')
        n = sum(stackarr.nbytes for stackarr in index['arrays'].values())
        num_items = index['num_items']
        total_n += n
        total_items += num_items
        print(f'  {num_items} items in {human_size(n)}')
    if 1 < len(dirs):
        print('total')
        print(f'  {total_items} items in {human_size(total_n)}')


def print_item_lengths(dirs, *, reduce='none', include_specifier=None) -> None:

    indices = [load_index(dirpath) for dirpath in dirs]
    keys = sorted({k for index in indices for k in index['fields'].keys()})

    if reduce == 'none':
        if include_specifier is None:
            include_specifier = 1 < len(dirs) and reduce == 'none'
        _item_lengths_csv(indices, keys, include_specifier=include_specifier)
    else:
        assert not include_specifier
        _item_lengths_reduce(indices, keys, reduce=reduce)


def _item_lengths_csv(indices, keys, *, include_specifier) -> None:

    if include_specifier:
        print(','.join(['index_path', 'item_num'] + keys))
    else:
        print(','.join(keys))

    def _field_len_str(field, i):
        if field is None:
            return ''
        return field['ends'][i] - field['starts'][i]

    for index in indices:

        _inflate_fields(index)

        num_items = index['num_items']
        fields    = index['fields']

        fields_seq = [(fields[k] if k in fields else None) for k in keys]

        for i in range(num_items):
            vals = [index.dirpath, i] if include_specifier else []
            vals += [_field_len_str(field, i) for field in fields_seq]
            print(','.join(map(str, vals)))

        # Unmap fields
        index.clear()


def _item_lengths_reduce(indices: Sequence[Index], keys: Sequence[str], *, reduce: Literal['min', 'max', 'reduce']) -> None:
    from typing import Callable
    reducefunc: Callable[[npt.ArrayLike], np.floating]
    reducefunc = dict(min=lambda arr: np.min(arr),
                      max=lambda arr: np.max(arr),
                      sum=lambda arr: np.sum(arr))[reduce]
    k_fields_gen = ((_inflate_field(index, k, f.copy())
                     for index in indices
                     if k in (f := index['fields']))
                    for k in keys)
    for k, k_field_gen in zip(keys, k_fields_gen):
        val = reducefunc([reducefunc(f['ends'] - f['starts'])
                          for f in k_field_gen])
        print(f'{k}: {val}')



def _rename_load_index_gen(args: argparse.Namespace) -> Iterable[Index]:

    for dirpath in args.dirs:

        index = load_index(dirpath)

        if args.old_must_exist and args.old not in index['fields']:
            print(f'field {args.old} does not exist in {index.dirpath}',
                  file=sys.stderr)
            sys.exit(1)

        if args.new_must_not_exist and args.new in index['fields']:
            print(f'field {args.new} already exists in {index.dirpath}',
                  file=sys.stderr)
            sys.exit(1)

        yield index


def rename_field(args: argparse.Namespace) -> None:

    def tqdm(it, *a, **kw):
        if args.progress:
            from tqdm import tqdm as actual
            return actual(it, *a, **kw)
        return it

    gen = _rename_load_index_gen(args)

    if args.progress and args.check_first:
        gen = tqdm(gen, 'loading index.json', total=len(args.dirs), leave=False)

    if args.check_first:
        gen = list(gen)

    if args.progress:
        gen = tqdm(gen, 'renaming field', total=len(args.dirs), leave=False)

    for index in gen:

        if args.old not in index['fields']:
            continue

        # Update index
        index['fields'][args.new] = index['fields'].pop(args.old)

        if args.new in index.get('masks', {}):
            index['masks'][args.new] = index['masks'].pop(args.old)

        upd_index = {'version': index['version'],
                     'fields': index['fields']}

        cur_index_path = index.dirpath / index_filename
        upd_index_path = index.dirpath / (index_filename + '.updated')

        old_array_path = index.field_array_path(args.old)
        new_array_path = index.field_array_path(args.new)

        old_slices_path = index.field_slices_path(args.old)
        new_slices_path = index.field_slices_path(args.new)

        if hasattr(tqdm, 'external_write_mode'):
            with tqdm.external_write_mode():
                print(f'{old_array_path} -> {new_array_path}')
                print(f'{old_slices_path} -> {new_slices_path}')

        if not args.dry_run:
            with open(upd_index_path, 'w') as f:
                json.dump(upd_index, f, indent=2)
            upd_index_path.rename(cur_index_path)
            old_array_path.rename(new_array_path)
            old_slices_path.rename(new_slices_path)


def change_field_type(dirs, field, new_dtype, progress=False) -> None:

    def tqdm(it, *a, **kw):
        if progress:
            from tqdm import tqdm as actual
            return actual(it, *a, **kw)
        return it


    new_dtype = np.dtype(new_dtype)

    for dirpath in tqdm(dirs):

        index = Index.from_path(dirpath)

        if not index.field_exists(field):
            print(f'{index.dirpath} does not contain a field {field!r}', file=sys.stderr)
            continue

        array_path     = index.field_array_path(field)
        array_path_tmp = array_path.with_suffix('.chtp-tmp.npy')

        shape, fortran_order, dtype = _read_npy_header(array_path)
        if dtype == new_dtype:
            continue

        if dtype.hasobject:
            array = np.load(array_path, allow_pickle=True)
        else:
            array = np.load(array_path, mmap_mode='r')

        np.save(array_path_tmp, array.astype(new_dtype))

        array_path_tmp.rename(array_path)


if __name__ == "__main__":
    main()
