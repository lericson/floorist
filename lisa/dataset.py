"""Floorist datasets: one Arrow IPC file per floor plan.

A dataset file `<building>_<plan>.arrow` is an uncompressed Arrow IPC *file*
(random access, memory-mapped, zero-copy). Each row is one sample, i.e. one
robot pose with its occupancy grid and segments. See COLUMNS for the columns.

Plan-level data is in the schema metadata under the key `floorist`, as JSON:

    format, version   'floorist', FORMAT_VERSION
    uuid              identifies this file, sidecars refer to it
    plan, source      '<building>_<plan>' and the floor plan XML path
    walls             the plan's wall segments, float64 [n, 2, 2], base64
    config            resolved `dataset` and `sampler` config sections
    created_by        the tool that wrote the file

It is in the schema rather than a separate file so a dataset is one file that
can be moved, globbed and published alone. The walls are small (tens of KiB).

Columns added later (predictions, evaluation results, CNN targets) go in
sidecar files `<building>_<plan>.arrow.d/<name>.arrow`, row-aligned with the
dataset and tied to it by its uuid. A Dataset reads them as extra columns.
Writing a sidecar never touches the dataset file, so readers that have it
mapped are unaffected, and dropping a sidecar is deleting a file.

Every column has a numpy view per row: list columns give [n, *shape] arrays,
fixed-size columns give [*shape] arrays, scalar columns give numpy scalars.
The field metadata key `shape` holds the per-row shape, None for the list
dimension.

`nearest_segments` (the walls near a pose in its grid frame) is not stored.
It is recomputed from the walls and the pose by nearest_segments().

Usage: python -m lisa.dataset {show,convert} ...
"""

from __future__ import annotations

import argparse
import base64
import errno
import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from glob import glob, has_magic
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence, cast

import numpy as np
import pyarrow as pa

log = logging.getLogger(__name__)

FORMAT_NAME    = 'floorist'
FORMAT_VERSION = 1
SIDECAR_FORMAT = 'floorist-sidecar'
META_KEY       = b'floorist'
SUFFIX         = '.arrow'
SIDECAR_SUFFIX = '.arrow.d'

# Rows per record batch when writing. Bounds writer memory, and is the unit
# of chunked column access.
BATCH_ROWS = 1024


@dataclass(frozen=True)
class ColumnSpec:
    "Per-row numpy dtype and shape, None as the first dimension for lists"
    dtype: np.dtype
    shape: tuple[int | None, ...]

    @property
    def is_list(self) -> bool:
        return bool(self.shape) and self.shape[0] is None

    @property
    def inner_shape(self) -> tuple[int, ...]:
        return cast(tuple[int, ...], tuple(self.shape[1:] if self.is_list else self.shape))

    def arrow_type(self) -> pa.DataType:
        tp = pa.from_numpy_dtype(self.dtype)
        n  = int(np.prod(self.inner_shape))
        if self.inner_shape:
            tp = pa.list_(tp, n)
        return pa.list_(tp) if self.is_list else tp

    def arrow_field(self, name: str) -> pa.Field:
        meta = {b'shape': json.dumps(list(self.shape)).encode()} if self.shape else None
        return pa.field(name, self.arrow_type(), nullable=False, metadata=meta)

    @classmethod
    def from_field(cls, f: pa.Field) -> ColumnSpec:
        tp = f.type
        is_list = pa.types.is_list(tp) or pa.types.is_large_list(tp)
        if is_list:
            tp = tp.value_type
        if pa.types.is_fixed_size_list(tp):
            tp = tp.value_type
        shape = json.loads(f.metadata[b'shape']) if f.metadata and b'shape' in f.metadata else []
        if is_list and not shape:
            shape = [None]
        return cls(pa.array([], type=tp).to_numpy().dtype, tuple(shape))

    @classmethod
    def infer(cls, arrays: Sequence[np.ndarray]) -> ColumnSpec:
        "Fixed shape if all arrays have the same shape, else a list of rows"
        dtype  = np.result_type(*arrays)
        # Arrow packs booleans into bits, which numpy cannot view.
        dtype  = np.dtype(np.uint8) if dtype == np.bool_ else dtype
        shapes = {np.shape(a) for a in arrays}
        if len(shapes) == 1:
            return cls(dtype, shapes.pop())
        inner = {s[1:] for s in shapes}
        if len(inner) != 1 or not all(shapes):
            raise ValueError(f'arrays must differ only in their first dimension: {shapes}')
        return cls(dtype, (None, *inner.pop()))


SEGMENTS = ColumnSpec(np.dtype(np.float32), (None, 2, 2))
VEC2     = ColumnSpec(np.dtype(np.float64), (2,))

COLUMNS: dict[str, ColumnSpec] = {  # ty: ignore[invalid-assignment]  # gridmap_cells is filled in below
    'item_num':         ColumnSpec(np.dtype(np.int64), ()),
    'scan_position':    VEC2,
    'scan_points':      ColumnSpec(np.dtype(np.float32), (None, 2)),
    'gridmap_origin':   VEC2,
    # Angle of gridmap_rotmat, as stored before. The matrix itself is stored
    # because cos/sin of the angle does not give back the exact matrix, and
    # nearest_segments() must reproduce the sampler's transform exactly.
    'gridmap_rotation': ColumnSpec(np.dtype(np.float64), ()),
    'gridmap_rotmat':   ColumnSpec(np.dtype(np.float64), (2, 2)),
    'gridmap_scale':    VEC2,
    'gridmap_cells':    None,  # shape from the config, see schema_columns()
    'input_segments':   SEGMENTS,
    'predict_segments': SEGMENTS,
}


def schema_columns(image_shape: Sequence[int]) -> dict[str, ColumnSpec]:
    h, w, *_ = image_shape
    return dict(COLUMNS, gridmap_cells=ColumnSpec(np.dtype(np.uint8), (h, w)))


###############################################################################
# Arrays to Arrow and back                                                    #
###############################################################################

def to_arrow(arrays: Sequence[np.ndarray], spec: ColumnSpec) -> pa.Array:
    "Arrow array of one row per array"
    tp = spec.arrow_type()
    if not spec.is_list:
        flat = np.asarray(arrays, dtype=spec.dtype)
        assert flat.shape[1:] == spec.shape, (flat.shape, spec)
        if not spec.shape:
            return pa.array(flat, type=tp)
        return pa.FixedSizeListArray.from_arrays(pa.array(flat.reshape(-1)), int(np.prod(spec.inner_shape)))
    inner   = spec.inner_shape
    lengths = np.array([len(a) for a in arrays], dtype=np.int64)
    offsets = np.zeros(len(arrays) + 1, dtype=np.int32)
    assert lengths.sum() < 2**31
    np.cumsum(lengths, out=offsets[1:])
    if len(arrays):
        values = np.concatenate([np.asarray(a, dtype=spec.dtype).reshape(-1, *inner) for a in arrays])
    else:
        values = np.empty((0, *inner), dtype=spec.dtype)
    values_pa = pa.array(values.reshape(-1))
    if inner:
        values_pa = pa.FixedSizeListArray.from_arrays(values_pa, int(np.prod(inner)))
    return pa.ListArray.from_arrays(pa.array(offsets), values_pa)


def _flat_numpy(arr: pa.Array) -> np.ndarray:
    "Zero-copy flat values of a (fixed-size list of) primitive array"
    while pa.types.is_fixed_size_list(arr.type):
        arr = arr.flatten()
    return arr.to_numpy(zero_copy_only=True)


@dataclass
class Chunk:
    "Numpy views of one record batch of a column. offsets is None if fixed-size."
    values:  np.ndarray
    offsets: np.ndarray | None

    def __len__(self) -> int:
        return len(self.values) if self.offsets is None else len(self.offsets) - 1

    def __getitem__(self, j: int) -> np.ndarray:
        if self.offsets is None:
            return self.values[j]
        return self.values[self.offsets[j]:self.offsets[j+1]]


def from_arrow(arr: pa.Array, spec: ColumnSpec) -> Chunk:
    if not spec.is_list:
        return Chunk(_flat_numpy(arr).reshape(len(arr), *spec.shape), None)
    offsets = arr.offsets.to_numpy(zero_copy_only=True)
    values  = _flat_numpy(arr.values).reshape(-1, *spec.inner_shape)
    return Chunk(values, offsets)


class Column:
    "Numpy views of a column, one Chunk per record batch"

    def __init__(self, name: str, spec: ColumnSpec, arrays: Sequence[pa.Array], starts: np.ndarray):
        self.name    = name
        self.spec    = spec
        self._arrays = arrays
        self._starts = starts
        self._chunks: list[Chunk] | None = None

    @property
    def chunks(self) -> list[Chunk]:
        if self._chunks is None:
            self._chunks = [from_arrow(a, self.spec) for a in self._arrays]
        return self._chunks

    def __len__(self) -> int:
        return int(self._starts[-1])

    def __getitem__(self, i: int) -> np.ndarray:
        k = np.searchsorted(self._starts, i, side='right') - 1
        if not 0 <= i < self._starts[-1]:
            raise IndexError(i)
        return self.chunks[k][i - self._starts[k]]

    def __iter__(self) -> Iterator[np.ndarray]:
        for chunk in self.chunks:
            for j in range(len(chunk)):
                yield chunk[j]

    @property
    def values(self) -> np.ndarray:
        "All values, zero-copy if there is one record batch"
        vals = [c.values if c.offsets is None else c.values[c.offsets[0]:c.offsets[-1]]
                for c in self.chunks]
        return vals[0] if len(vals) == 1 else np.concatenate(vals)

    @property
    def offsets(self) -> np.ndarray:
        "Row offsets into values, for list columns"
        if not self.spec.is_list:
            raise TypeError(f'{self.name} is not a list column')
        offs, base = [np.zeros(1, dtype=np.int64)], 0
        for c in self.chunks:
            assert c.offsets is not None
            offs.append(c.offsets[1:] - c.offsets[0] + base)
            base += c.offsets[-1] - c.offsets[0]
        return np.concatenate(offs)


###############################################################################
# Plans and nearest segments                                                  #
###############################################################################

def _encode_array(arr: np.ndarray) -> dict[str, Any]:
    arr = np.ascontiguousarray(arr, dtype='<f8')
    return {'dtype': '<f8', 'shape': list(arr.shape),
            'data': base64.b64encode(arr.tobytes()).decode('ascii')}


def _decode_array(d: Mapping[str, Any]) -> np.ndarray:
    arr = np.frombuffer(base64.b64decode(d['data']), dtype=d['dtype'])
    return arr.reshape(d['shape'])


@dataclass
class Plan:
    "Plan-level metadata of a dataset file"
    plan:       str
    source:     str
    walls:      np.ndarray | None
    config:     dict[str, Any] = field(default_factory=dict)
    created_by: str = ''
    uuid:       str = field(default_factory=lambda: uuid.uuid4().hex)
    extra:      dict[str, Any] = field(default_factory=dict)

    @property
    def max_num_segments_sample(self) -> int:
        return self.config['dataset']['max_num_segments_sample']

    def to_json(self) -> bytes:
        d = {'format': FORMAT_NAME, 'version': FORMAT_VERSION, 'uuid': self.uuid,
             'plan': self.plan, 'source': self.source,
             'walls': None if self.walls is None else _encode_array(self.walls),
             'config': self.config, 'created_by': self.created_by, **self.extra}
        return json.dumps(d).encode()

    @classmethod
    def from_json(cls, data: bytes) -> Plan:
        d = json.loads(data)
        if d.pop('format', None) != FORMAT_NAME:
            raise ValueError('not a floorist dataset')
        if (version := d.pop('version')) > FORMAT_VERSION:
            raise ValueError(f'dataset format version {version} is newer than {FORMAT_VERSION}')
        walls = d.pop('walls')
        known = {'plan', 'source', 'config', 'created_by', 'uuid'}
        return cls(walls=None if walls is None else _decode_array(walls),
                   extra={k: v for k, v in d.items() if k not in known},
                   **{k: v for k, v in d.items() if k in known})


def select_nearest(walls: np.ndarray, origin: np.ndarray, rotmat: np.ndarray, max_num: int) -> np.ndarray:
    "Walls in the grid frame at origin, rotmat, nearest first, at most max_num"
    from lisa.annotate.segorder import order_segments
    near = (walls - origin) @ rotmat
    near = order_segments(near, order='distance')
    near = near[:max_num]
    return near.reshape(-1, 2, 2)


def nearest_segments(plan: Plan, row: Mapping[str, np.ndarray]) -> np.ndarray:
    "The nearest_segments that floorist.lisa (now lisa) used to store for *row*, float64"
    if plan.walls is None:
        raise ValueError(f'{plan.plan}: no walls stored, cannot compute nearest segments')
    return select_nearest(plan.walls, row['gridmap_origin'], row['gridmap_rotmat'],
                          plan.max_num_segments_sample)


###############################################################################
# Reading                                                                     #
###############################################################################

def sidecar_dir(path: str | os.PathLike[str]) -> Path:
    path = Path(path)
    return path.with_name(path.name[:-len(SUFFIX)] + SIDECAR_SUFFIX)


def sidecar_path(path: str | os.PathLike[str], name: str) -> Path:
    return sidecar_dir(path) / f'{name}{SUFFIX}'


class _File:
    "A memory-mapped Arrow IPC file"

    def __init__(self, path: Path):
        self.path    = path
        self.source  = pa.memory_map(str(path), 'r')
        self.reader  = pa.ipc.open_file(self.source)
        self.schema  = self.reader.schema
        self.batches = [self.reader.get_batch(i) for i in range(self.reader.num_record_batches)]
        self.starts  = np.cumsum([0] + [b.num_rows for b in self.batches])
        self.meta    = json.loads(self.schema.metadata[META_KEY]) if self.schema.metadata else {}

    def __len__(self) -> int:
        return int(self.starts[-1])

    def column(self, name: str) -> Column:
        f = self.schema.field(name)
        return Column(name, ColumnSpec.from_field(f), [b.column(name) for b in self.batches], self.starts)


class Dataset:
    """A dataset file and its sidecars.

    len(ds) is the number of samples, ds[i] a dict of numpy views of row i,
    ds.column(name) gives per-chunk values and offsets. ds.plan is the plan
    metadata, ds.nearest_segments(i) recomputes the walls near sample i.
    """

    def __init__(self, path: str | os.PathLike[str], *, sidecars: bool = True):
        self.path  = Path(path)
        self._main = _File(self.path)
        meta       = self._main.schema.metadata or {}
        if META_KEY not in meta:
            raise ValueError(f'{self.path}: not a floorist dataset')
        self.plan  = Plan.from_json(meta[META_KEY])
        self._files: dict[str, _File] = {name: self._main for name in self._main.schema.names}
        if sidecars and sidecar_dir(self.path).is_dir():
            for sc_path in sorted(sidecar_dir(self.path).glob(f'*{SUFFIX}')):
                self._add_sidecar(_File(sc_path))
        self._columns: dict[str, Column] = {}

    def _add_sidecar(self, sc: _File) -> None:
        if sc.meta.get('format') != SIDECAR_FORMAT:
            log.warning('%s: not a sidecar, ignored', sc.path)
        elif sc.meta.get('base_uuid') != self.plan.uuid or len(sc) != len(self):
            log.warning('%s: written for another version of %s, ignored', sc.path, self.path.name)
        else:
            for name in sc.schema.names:
                if name in self._files:
                    raise ValueError(f'{sc.path}: column {name} also in {self._files[name].path}')
                self._files[name] = sc

    def __repr__(self) -> str:
        return f'<Dataset {str(self.path)!r}, {len(self)} rows>'

    def __len__(self) -> int:
        return len(self._main)

    @property
    def names(self) -> list[str]:
        return list(self._files)

    def __contains__(self, name: str) -> bool:
        return name in self._files

    def column(self, name: str) -> Column:
        if name not in self._columns:
            self._columns[name] = self._files[name].column(name)
        return self._columns[name]

    def row(self, i: int, columns: Iterable[str] | None = None) -> dict[str, np.ndarray]:
        columns = self.names if columns is None else columns
        return {name: self.column(name)[i] for name in columns}

    def __getitem__(self, i: int) -> dict[str, np.ndarray]:
        return self.row(i)

    def __iter__(self) -> Iterator[dict[str, np.ndarray]]:
        return (self.row(i) for i in range(len(self)))

    def nearest_segments(self, i: int) -> np.ndarray:
        return nearest_segments(self.plan, self.row(i, ('gridmap_origin', 'gridmap_rotmat')))

    def record_batches(self) -> list[pa.RecordBatch]:
        "Record batches of the dataset file, without sidecars"
        return self._main.batches


def has_column(path: str | os.PathLike[str], name: str) -> bool:
    return name in Dataset(path)


def expand_paths(spec: Iterable[str | os.PathLike[str]]) -> list[Path]:
    """Dataset files from *spec*: .arrow files, directories of them, globs,
    and @FILE to read such paths from FILE, one per line."""
    result = []
    for thing in map(str, spec):
        if thing.startswith('@'):
            pathstrs = Path(thing[1:]).read_text().splitlines()
        elif has_magic(thing):
            pathstrs = sorted(glob(thing))
        else:
            pathstrs = [thing]
        for path in map(Path, pathstrs):
            if path.name.endswith(SIDECAR_SUFFIX):
                continue
            elif not path.exists():
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path))
            elif path.is_dir() and (path / 'index.json').exists():
                raise ValueError(f'{path} is an old stackarrs dataset, convert it with '
                                 f'python -m lisa.dataset convert')
            elif path.is_dir():
                files = sorted(p for p in path.glob(f'*{SUFFIX}') if p.is_file())
                if not files:
                    raise FileNotFoundError(errno.ENOENT, f'no {SUFFIX} files in directory', str(path))
                result.extend(files)
            else:
                result.append(path)
    return result


###############################################################################
# Writing                                                                     #
###############################################################################

class Writer:
    """Write a dataset or sidecar file in record batches of about batch_rows.

    Rows go to a temporary file next to *path* that is renamed to *path* by
    close(), so readers never see a partial file. On error, the temporary
    file is removed. Use as a context manager.
    """

    def __init__(self, path: str | os.PathLike[str], columns: Mapping[str, ColumnSpec],
                 meta: bytes, *, batch_rows: int = BATCH_ROWS, overwrite: bool = False):
        self.path       = Path(path)
        self.columns    = dict(columns)
        self.batch_rows = batch_rows
        self.num_rows   = 0
        if not overwrite and self.path.exists():
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(self.path))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.schema   = pa.schema([spec.arrow_field(name) for name, spec in self.columns.items()],
                                  metadata={META_KEY: meta})
        self.tmp_path = self.path.with_name(f'.{self.path.name}.{os.getpid()}.tmp')
        self._sink    = pa.OSFile(str(self.tmp_path), 'wb')
        self._writer  = pa.ipc.new_file(self._sink, self.schema)
        self._pending: dict[str, list[np.ndarray]] = {name: [] for name in self.columns}

    def write(self, rows: Mapping[str, Sequence[np.ndarray] | np.ndarray]) -> None:
        "Append rows given as one sequence of per-row arrays per column"
        if set(rows) != set(self.columns):
            raise ValueError(f'columns {sorted(rows)} != {sorted(self.columns)}')
        lens = {len(v) for v in rows.values()}
        assert len(lens) == 1, lens
        for name, arrays in rows.items():
            self._pending[name].extend(arrays)
        if self.batch_rows <= len(self._pending[next(iter(self.columns))]):
            self.flush()

    def write_batch(self, batch: pa.RecordBatch) -> None:
        "Append an Arrow record batch with this file's schema"
        self.flush()
        self._writer.write_batch(batch.cast(self.schema) if batch.schema != self.schema else batch)
        self.num_rows += batch.num_rows

    def flush(self) -> None:
        n = len(self._pending[next(iter(self.columns))])
        if not n:
            return
        arrays = [to_arrow(self._pending[name], spec) for name, spec in self.columns.items()]
        self._writer.write_batch(pa.RecordBatch.from_arrays(arrays, schema=self.schema))
        self.num_rows += n
        self._pending = {name: [] for name in self.columns}

    def close(self) -> None:
        self.flush()
        self._writer.close()
        self._sink.close()
        os.replace(self.tmp_path, self.path)

    def abort(self) -> None:
        self._sink.close()
        self.tmp_path.unlink(missing_ok=True)

    def __enter__(self) -> Writer:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()


def write_sidecar(path: str | os.PathLike[str], name: str,
                  columns: Mapping[str, Sequence[np.ndarray]], *, overwrite: bool = False) -> Path:
    """Write per-row arrays for each column to sidecar *name* of dataset *path*.
    Column specs are inferred from the arrays."""
    ds = Dataset(path, sidecars=False)
    specs = {k: ColumnSpec.infer(arrays) for k, arrays in columns.items()}
    meta = json.dumps({'format': SIDECAR_FORMAT, 'version': FORMAT_VERSION,
                       'base_uuid': ds.plan.uuid, 'base': ds.path.name}).encode()
    out = sidecar_path(path, name)
    with Writer(out, specs, meta, overwrite=overwrite) as w:
        w.write(columns)
        w.flush()
        if w.num_rows != len(ds):
            raise ValueError(f'{w.num_rows} rows for {len(ds)} rows in {ds.path}')
    return out


###############################################################################
# Converting stackarrs datasets                                               #
###############################################################################

def _stackarrs_load(dirpath: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    "Fields of a stackarrs directory as (stacked array, slices)"
    names = set(json.loads((dirpath / 'index.json').read_text())['fields'])
    names |= {p.name[:-len('.slices.npy')] for p in dirpath.glob('*.slices.npy')}
    fields = {}
    for name in sorted(names):
        arr_path, slices_path = dirpath / f'{name}.npy', dirpath / f'{name}.slices.npy'
        if arr_path.exists() and slices_path.exists():
            fields[name] = (np.load(arr_path, mmap_mode='r'), np.load(slices_path, mmap_mode='r'))
    return fields


def _find_xml(dirpath: Path, fields, kth_dir: Path | None) -> Path | None:
    "Floor plan XML of a stackarrs directory, found under kth_dir"
    candidates = []
    if 'floorplan' in fields:
        arr, slices = fields['floorplan']
        p = Path(str(arr[slices[0][0]]))
        candidates.append((p.parent.name, p.stem))
    if dirpath.name == 'lidar_samples':
        candidates.append((dirpath.parent.parent.name, dirpath.parent.name))
    if '_' in dirpath.name:
        candidates.append(tuple(dirpath.name.split('_', 1)))
    for building, plan in candidates:
        for base in ([kth_dir] if kth_dir else []):
            if (xml := base / building / f'{plan}.xml').exists():
                return xml
        if dirpath.name == 'lidar_samples' and (xml := dirpath.parent.with_suffix('.xml')).exists():
            return xml
    return None


def plan_walls(xml: Path, cfg) -> np.ndarray:
    "Wall segments of a floor plan, as lisa extracts them"
    from lisa.floorplans import kth as floorplans_kth
    from lisa.simulate.sampler import Environment, lidar_from_config
    env = Environment(floorplans_kth.load(xml), lidar_from_config(cfg.sampler), cfg.sampler)
    return env.segments


BASE_FIELDS = {'floorplan', 'nearest_segments', *COLUMNS}


def convert(dirpath: Path, out_path: Path, cfg, *, kth_dir: Path | None, overwrite: bool = False,
            check_rows: int = 100) -> None:
    """Convert stackarrs directory *dirpath* to dataset file *out_path*. Fields
    other than the base columns go to sidecars. Segments are kept as stored,
    not re-annotated."""
    from lisa.config import to_dict

    fields = _stackarrs_load(dirpath)
    slices0 = next(iter(fields.values()))[1]
    num_rows = len(slices0)

    def rows(name, a, b):
        arr, slices = fields[name]
        return [arr[s:e] for s, e in slices[a:b]]

    xml = _find_xml(dirpath, fields, kth_dir)
    if xml is None:
        log.warning('%s: floor plan XML not found, no walls stored (try --kth-dir)', dirpath)
        walls = None
    else:
        log.info('%s: walls from %s', dirpath, xml)
        walls = plan_walls(xml, cfg)

    if xml is not None:
        plan_name = f'{xml.parent.name}_{xml.stem}'
    else:
        plan_name = out_path.name[:-len(SUFFIX)]

    dataset_cfg = to_dict(cfg.dataset)
    dataset_cfg.pop('paths', None)
    plan = Plan(plan=plan_name, source=str(xml) if xml else '', walls=walls,
                config={'dataset': dataset_cfg, 'sampler': to_dict(cfg.sampler)},
                created_by='lisa.dataset convert',
                extra={'converted_from': str(dirpath)})

    columns = schema_columns(cfg.dataset.image_shape)
    if (missing := {'gridmap_cells', 'gridmap_origin', 'gridmap_rotation', 'gridmap_scale',
                    'input_segments', 'predict_segments'} - set(fields)):
        raise ValueError(f'{dirpath}: missing fields {sorted(missing)}')

    with Writer(out_path, columns, plan.to_json(), overwrite=overwrite) as w:
        for a in range(0, num_rows, BATCH_ROWS):
            b = min(a + BATCH_ROWS, num_rows)
            rot = np.array([r[0] for r in rows('gridmap_rotation', a, b)], dtype=np.float64)
            c, s = np.cos(rot), np.sin(rot)
            item_num = (np.concatenate(rows('item_num', a, b)) if 'item_num' in fields
                        else np.arange(a, b))
            w.write({'item_num':         item_num,
                     'scan_position':    [r[0] for r in rows('scan_position', a, b)] if 'scan_position' in fields
                                         else [r[0] for r in rows('gridmap_origin', a, b)],
                     'scan_points':      rows('scan_points', a, b) if 'scan_points' in fields
                                         else [np.zeros((0, 2))]*(b - a),
                     'gridmap_origin':   [r[0] for r in rows('gridmap_origin', a, b)],
                     'gridmap_rotation': rot,
                     'gridmap_rotmat':   np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], -2),
                     'gridmap_scale':    [r[0] for r in rows('gridmap_scale', a, b)],
                     'gridmap_cells':    [r[0] for r in rows('gridmap_cells', a, b)],
                     'input_segments':   rows('input_segments', a, b),
                     'predict_segments': rows('predict_segments', a, b)})

    ds = Dataset(out_path, sidecars=False)
    log.info('%s: %d rows written to %s', dirpath, len(ds), out_path)

    if walls is not None and 'nearest_segments' in fields and check_rows:
        # The rotation matrix is rebuilt from the stored angle, and the walls
        # may be extracted differently than when the data was made, so only
        # report how well they agree.
        idx = np.unique(np.linspace(0, num_rows - 1, min(check_rows, num_rows)).astype(int))
        arr, slices = fields['nearest_segments']
        same = close = 0
        for i in idx:
            old = arr[slices[i][0]:slices[i][1]]
            new = ds.nearest_segments(int(i))
            same  += old.shape == new.shape and np.array_equal(old, new)
            close += old.shape == new.shape and np.allclose(old, new, atol=1e-6)
        log.info('  recomputed nearest_segments: %d/%d rows identical, %d/%d within 1e-6',
                 same, len(idx), close, len(idx))

    for name in sorted(set(fields) - BASE_FIELDS):
        arrays = rows(name, 0, num_rows)
        # stackarrs stored fixed-size arrays with a leading unit dimension.
        if all(len(arr) == 1 for arr in arrays) and len({arr.shape for arr in arrays}) == 1:
            arrays = [arr[0] for arr in arrays]
        out = write_sidecar(out_path, name, {name: arrays}, overwrite=overwrite)
        log.info('  field %s written to %s', name, out)


###############################################################################
# Command line                                                                #
###############################################################################

def show(paths: Sequence[Path]) -> None:
    from lisa.utils import human_size
    total_rows = total_bytes = 0
    for path in expand_paths(paths):
        ds = Dataset(path)
        size = path.stat().st_size
        print(f'{path} ({human_size(size)})')
        print(f'  plan {ds.plan.plan}, source {ds.plan.source or "?"}, '
              f'{"no" if ds.plan.walls is None else len(ds.plan.walls)} walls, '
              f'by {ds.plan.created_by}')
        for name in ds.names:
            col = ds.column(name)
            where = '' if ds._files[name] is ds._main else f'  [{ds._files[name].path.name}]'
            print(f'  {name}: {col._arrays[0].type if col._arrays else "?"} '
                  f'shape {list(col.spec.shape)}{where}')
        print(f'  {len(ds)} rows in {len(ds._main.batches)} record batches')
        total_rows  += len(ds)
        total_bytes += size
    print(f'total {total_rows} rows in {human_size(total_bytes)}')


_ap = argparse.ArgumentParser(prog='python -m lisa.dataset', description=__doc__.splitlines()[0])
_ap.add_argument('--debug', default=False, action='store_true')
_ap_sub = _ap.add_subparsers(dest='command', required=True)

_ap_show = _ap_sub.add_parser('show', help='show columns and sizes')
_ap_show.add_argument('paths', nargs='+', type=Path)

_ap_conv = _ap_sub.add_parser('convert', help='convert stackarrs directories',
                              description='Convert stackarrs directories to OUT_DIR/<building>_<plan>.arrow. '
                              'Segments are kept as stored. Walls are taken from the floor plan XML. '
                              'Config overrides (e.g. --dataset=kth_30m) select the config sections '
                              'stored with the data and used to extract walls.')
_ap_conv.add_argument('dirs', nargs='+', type=Path, metavar='OLD_STACKARRS_DIR')
_ap_conv.add_argument('--output-dir', '-o', type=Path, required=True, metavar='OUT_DIR')
_ap_conv.add_argument('--kth-dir', type=Path, default=Path('ds/kth_floorplans'),
                      help='where to find <building>/<plan>.xml (default: %(default)s)')
_ap_conv.add_argument('--force', '-f', default=False, action='store_true', help='overwrite existing')


def main(args=None) -> None:
    from lisa.config import parse_args
    cfg, ns = parse_args(args, parser=_ap)
    # lisa/__init__.py has set up logging.
    logging.root.setLevel(logging.DEBUG if ns.debug else logging.INFO)

    if ns.command == 'show':
        show(ns.paths)
    elif ns.command == 'convert':
        for dirpath in ns.dirs:
            fields = _stackarrs_load(dirpath)
            xml = _find_xml(dirpath, fields, ns.kth_dir)
            name = f'{xml.parent.name}_{xml.stem}' if xml else dirpath.name
            convert(dirpath, ns.output_dir / f'{name}{SUFFIX}', cfg,
                    kth_dir=ns.kth_dir, overwrite=ns.force)


if __name__ == '__main__':
    main()
