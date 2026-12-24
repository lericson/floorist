"""Typed configuration, loaded from TOML.

A config file holds named sections, one table per kind, and a [global] table
that selects one section of each kind by name:

    [global]
    model    = "floorist"
    dataset  = "kth_15m"
    training = "default"
    sampler  = "default"

    [models.floorist]
    type      = "floorist"
    embed_dim = 512
    ...

    [models.floorist_shared]
    base = "floorist"
    shared_segment_embedding = true

`base` inherits from another section of the same kind, and `type` picks the
dataclass for kinds that have more than one. Command line overrides apply to
the selected section of a kind, after the selection itself:

    --model=floorist_shared --training.batch_size=2 --model.decoder.dropout=0.0

Values are TOML; anything that does not parse as TOML is taken as a string.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import sys
import tomllib
import types
import typing
from copy import deepcopy
from dataclasses import MISSING, dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Iterable, Literal, Sequence

from .types import Modality

DEFAULT_PATH = Path(__file__).parent / 'configs' / 'floorist.toml'


class ConfigError(ValueError):
    pass


# Registries of names to dataclasses, for kinds selected by `type`
_registries: dict[type, dict[str, type]] = {}


def _registry(cls):
    _registries[cls] = {}
    return cls


def _registered(name: str):
    def decorator(cls):
        [registry] = [_registries[base] for base in cls.__mro__ if base in _registries]
        registry[name] = cls
        cls.type = name
        return cls
    return decorator


section = dataclass(frozen=True, kw_only=True)


###############################################################################
# Sections                                                                    #
###############################################################################

@section
class GlobalConfig:
    model:    str
    dataset:  str
    training: str
    sampler:  str

    # Torch device, or "auto" for cuda if available, else cpu
    device:   str = 'auto'
    dtype:    str = 'float32'

    # Comment set by user
    comment:  str = ''


@section
class DatasetConfig:
    # Quantization lattice side length. You want Q - 1 to have many factors.
    Q: int

    # Metric scale side length
    S: float

    # The dicing grid is used to subdivide segments in a predictable way. The
    # dicing factor must divide Q - 1.
    dicing_factor: int

    max_num_segments_sample: int

    # Dataset .arrow files, or directories of them. Globs are expanded, and
    # @FILE reads paths from FILE.
    paths: list[str] = field(default_factory=list)

    # Validate on these instead of a split of paths, e.g. held-out buildings.
    validation_paths: list[str] = field(default_factory=list)

    def __post_init__(self):
        if (self.Q - 1) % self.dicing_factor:
            raise ConfigError(f'dicing_factor = {self.dicing_factor} must divide Q - 1 = {self.Q - 1}')

    @property
    def dataset_scale(self) -> tuple[float, float]:
        return self.S, self.S

    @property
    def embedding_scale(self) -> tuple[float, float]:
        return self.S, self.S

    @property
    def vertex_grid_size(self) -> tuple[int, int]:
        return self.Q, self.Q

    @property
    def image_format(self) -> str:
        return f'{self.Q}x{self.Q}x1'

    @property
    def image_shape(self) -> tuple[int, int, int]:
        return self.Q, self.Q, 1

    @property
    def dicing_grid_size(self) -> int:
        return (self.Q - 1)//self.dicing_factor + 1

    @property
    def dicing_grid_scale(self) -> float:
        return self.S*(1 - 1/self.Q)


@section
class SamplerConfig:
    # Grid size for the BFS-based planning costmap.
    dist_grid_shape: tuple[int, int]

    # Truncate distance field at this many meters.
    dist_grid_trunc_dist: float

    # Number of positions to pick sampling points from.
    max_num_points: int

    # Minimum distance between sampled locations.
    min_point_dist: float

    # Sampled points must be this far from nearest wall in meters.
    wall_dist_threshold: float

    # Collapse vertex clusters less than
    cluster_points_dist: float

    # Minimum projected length in trimming operation, larger means more aggresive.
    trim_min_cost: float

    # Sampled paths must be this long in meters
    path_len_min: float
    path_len_max: float

    # Interpolation points decide where to generate LIDAR samples
    interpolate_dist: float
    interpolate_max_points: int

    lidar_num_points: int = 720
    lidar_r_max: float = 4.5

    # Which path between two positions: 'first' descends to the neighbor with
    # least cost-to-go (near-shortest, biased by neighbor order; the paper's
    # data), 'sample' draws uniformly among all shortest paths.
    path_choice: str = 'first'

    # Keep at most this many of a plan's paths (after the seeded shuffle);
    # 0 keeps all. Big plans have thousands.
    max_num_paths: int = 0

    # Trace floor plan outlines along the walls instead of jumping across
    # gaps (floorist.polylines.outline). The outlines decide which windows are
    # exterior; interior windows are cut out of the walls (see-through, and
    # missing from the targets). False is how the paper's data and the
    # released test set were made, with a bug that disabled this; with True,
    # 21 of 165 plans classify 1-7 windows differently.
    outline_follow_graph: bool = False

    def __post_init__(self):
        if not math.isclose(self.path_len_max, self.interpolate_dist*self.interpolate_max_points):
            raise ConfigError('path_len_max must equal interpolate_dist*interpolate_max_points')
        if self.path_choice not in ('first', 'sample'):
            raise ConfigError(f"path_choice must be 'first' or 'sample', not {self.path_choice!r}")


@section
class TrainingConfig:
    validation_split: float
    batch_size:       int
    learning_rate:    float
    training_steps:   int
    sample_steps:     int
    report_steps:     int
    validate_steps:   int
    save_steps:       int

    num_sample_batches:   int
    num_validate_batches: int

    # Learning rate schedule over optimizer steps: linear warmup, then
    # 'constant' or 'cosine' decay to min_lr_ratio*learning_rate at the end.
    lr_schedule:          str   = 'constant'
    warmup_steps:         int   = 0
    min_lr_ratio:         float = 0.1

    # Clip the global gradient norm to this before each optimizer step; 0 is
    # off. Pre-norm decoders diverge at high learning rates without it.
    grad_clip:            float = 0.0

    ema_alpha: float

    start_step:       int  = 0
    accumulate_steps: int  = 1
    timings_steps:    int  = 0
    dump_parameters:  bool = False
    detect_anomalies: bool = False

    # Initialize the model from these weights (a state dict file), e.g. a
    # pretrained model. Loaded strictly; empty for random initialization.
    init_from:        str  = ''

    # Continue the run from model_filename and the optimizer state and step in
    # checkpoint.pt next to it.
    resume:           bool = False

    # Where weights are saved during training (and read by predict/evaluate)
    model_filename:   str  = './model.pt'

    @property
    def checkpoint_filename(self) -> Path:
        return Path(self.model_filename).with_name('checkpoint.pt')

    def __post_init__(self):
        if self.report_steps and self.validate_steps % self.report_steps:
            raise ConfigError('report_steps must divide validate_steps')


@_registry
@section
class ImageEncoderConfig:
    type: ClassVar[str]


@_registered('vit')
@section
class ViTConfig(ImageEncoderConfig):
    patch_size: int
    num_layers: int
    num_heads:  int
    hidden_dim: int
    dropout:    float


@section
class DecoderConfig:
    num_layers:      int
    nhead:           int
    activation:      str
    dim_feedforward: int
    dropout:         float

    # 'rztx': Floorist's ReZero layer. 'prenorm': a standard pre-norm layer
    # with a zero-initialized gate per sublayer (floorist/g2/decoder.py).
    layer:           str  = 'rztx'

    # 2D rotary position embeddings in the decoder's attention, from the
    # tokens' positions in the grid (prenorm only).
    rope2d:          bool = False

    def __post_init__(self):
        if self.layer not in ('rztx', 'prenorm'):
            raise ConfigError(f'unknown decoder layer {self.layer!r}')
        if self.rope2d and self.layer != 'prenorm':
            raise ConfigError('rope2d needs decoder.layer = "prenorm"')


@_registry
@section
class ModelConfig:
    """Base of model configs. Data geometry fields (image_shape etc.) are
    filled in from the dataset when not given, so that a model config alone
    describes the model."""
    type: ClassVar[str]
    modalities: list[Modality]


@_registered('floorist')
@section
class FlooristConfig(ModelConfig):
    # Embedding dimension
    embed_dim: int

    # Should we share embeddings of inputs and prediction tokens
    shared_segment_embedding: bool

    # Maximum number of segments in embedding
    max_num_segments_embed: int

    re_zero: bool
    sliced_tensors: bool = True

    # Clear the window bit of input gridmaps (the exp_3a ablation)
    mask_windows: bool = False

    # How vertex tokens are embedded and projected to logits: 'table' (one
    # learned row per vertex), 'structured' (a sum of learned row, column,
    # radius and dicing phase embeddings, plus a per-vertex residual), or
    # 'fourier' (a learned linear map of Fourier features of row, column,
    # radius and dicing phase, plus a per-vertex residual).
    vertex_embedding: str = 'table'

    # For 'structured' and 'fourier': which parts make up a vertex row
    # (row, col, radius, dice), and whether a per-vertex residual is added.
    vertex_features: list[str] = field(default_factory=lambda: ['row', 'col', 'radius', 'dice'])
    vertex_residual: bool = True

    # Put each segment's endpoint nearer the robot first (ties by vertex
    # index). The data's endpoints are mostly in lexicographic order, but the
    # training jitter rotates and flips them without re-sorting, so to the
    # model the order is one of 8 rules, and Floorist spends ~14 % of its loss
    # on it. Nearer-first is applied after the jitter and is unchanged by it.
    canonical_endpoints: bool = False

    # Re-sort segments when tokenizing, by one rule for vertices: key =
    # (squared radius, row-major index). Endpoints by key (implies
    # canonical_endpoints), segments lexicographically by their endpoints'
    # keys, so first endpoints come in nondecreasing key order. The data's
    # distance order is computed before quantization: ~19 % of adjacent target
    # pairs tie on the vertex grid, in an order the model cannot see.
    canonical_order: bool = False

    # Mask the context's STOP token and padding out of cross-attention.
    # Floorist did not: they are zero vectors, so every query also attends to
    # their many identical keys (the key bias), a sink whose weight grows with
    # the number of empty context positions.
    mask_memory: bool = False

    image_encoder: ImageEncoderConfig
    decoder:       DecoderConfig

    # From the dataset
    image_shape:      tuple[int, int, int] | None = None
    vertex_grid_size: tuple[int, int] | None = None
    embedding_scale:  tuple[float, float] | None = None
    dicing_factor:    int | None = None

    def __post_init__(self):
        if 'target_segments' not in self.modalities:
            raise ConfigError('modalities must include target_segments')
        if self.vertex_embedding not in ('table', 'structured', 'fourier'):
            raise ConfigError(f'unknown vertex_embedding {self.vertex_embedding!r}')
        if (unknown := set(self.vertex_features) - {'row', 'col', 'radius', 'dice'}) or not self.vertex_features:
            raise ConfigError(f'vertex_features must be a non-empty subset of row, col, radius, dice, not {self.vertex_features}')


@_registered('flooral')
@section
class FlooralConfig(FlooristConfig):
    """Floorist with architecture fixes: the decoder's feed-forward block gets
    its own layer norm (Floorist reuses the cross-attention's norm2, leaving
    norm3 unused). Floorist weights load, but compute something else unless
    each layer's norm2 is copied into norm3."""


@_registered('cnn')
@section
class CNNConfig(ModelConfig):
    "Dense prediction baseline"

    # A torchvision model name, or diy, diy_vit, unet, unet_fpn, deeplab
    backbone: str

    # Only for diy_vit
    embed_dim: int = 512
    re_zero:   bool = True
    vit:       ViTConfig | None = None

    # From the dataset
    image_shape: tuple[int, int, int] | None = None

    def __post_init__(self):
        if 'target_gridmap' not in self.modalities:
            raise ConfigError('modalities must include target_gridmap')
        if self.backbone == 'diy_vit' and self.vit is None:
            raise ConfigError('backbone diy_vit needs a vit table')


# Kinds of named sections: global key -> (table name, base dataclass)
KINDS: dict[str, tuple[str, type]] = {'model':    ('models',    ModelConfig),
                                      'dataset':  ('datasets',  DatasetConfig),
                                      'training': ('trainings', TrainingConfig),
                                      'sampler':  ('samplers',  SamplerConfig)}


@dataclass(frozen=True)
class Config:
    "A resolved config: the [global] table, and the selected section of each kind"
    global_:  GlobalConfig
    model:    ModelConfig
    dataset:  DatasetConfig
    training: TrainingConfig
    sampler:  SamplerConfig

    def __post_init__(self):
        geometry = {'image_shape':      self.dataset.image_shape,
                    'vertex_grid_size': self.dataset.vertex_grid_size,
                    'embedding_scale':  self.dataset.embedding_scale,
                    'dicing_factor':    self.dataset.dicing_factor}
        changes = {}
        for name, value in geometry.items():
            if not hasattr(self.model, name):
                continue
            elif (have := getattr(self.model, name)) is None:
                changes[name] = value
            elif have != value:
                raise ConfigError(f'models.{self.global_.model}.{name} = {_plain(have)} disagrees '
                                  f'with datasets.{self.global_.dataset}, which gives {_plain(value)}')
        if changes:
            object.__setattr__(self, 'model', dataclasses.replace(self.model, **changes))

    @property
    def device(self):
        import torch
        if self.global_.device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return torch.device(self.global_.device)

    @property
    def dtype(self):
        import torch
        return getattr(torch, self.global_.dtype)

    def replace(self, **changes) -> Config:
        "Replace fields of sections, e.g. cfg.replace(dataset={'paths': [...]})"
        return dataclasses.replace(self, **{kind: dataclasses.replace(getattr(self, kind), **change)
                                            for kind, change in changes.items()})

    def to_tables(self) -> dict[str, Any]:
        "Fully resolved TOML tables, loadable without base references"
        tables = {'global': to_dict(self.global_)}
        for kind, (table, _) in KINDS.items():
            tables[table] = {getattr(self.global_, kind): to_dict(getattr(self, kind))}
        return tables

    def dumps(self, *, header: str = '') -> str:
        return dumps(self.to_tables(), header=header)

    def save(self, path: str | Path, *, header: str = '') -> None:
        Path(path).write_text(self.dumps(header=header), encoding='utf-8')


###############################################################################
# Loading and resolving                                                       #
###############################################################################

def load(path: str | Path = DEFAULT_PATH, overrides: Iterable[tuple[str, Any]] = ()) -> Config:
    "Load and resolve config file *path*, applying (dotted key, value) overrides"
    with open(path, 'rb') as f:
        raw = tomllib.load(f)
    return resolve(raw, overrides)


def resolve(raw: dict[str, Any], overrides: Iterable[tuple[str, Any]] = ()) -> Config:

    tables = {table for table, _ in KINDS.values()}
    if (unknown := set(raw) - tables - {'global'}):
        raise ConfigError(f'unknown table(s) {", ".join(sorted(unknown))}; '
                          f'valid tables: global, {", ".join(sorted(tables))}')

    globals_ = dict(raw.get('global', {}))
    changes: dict[str, list[tuple[list[str], Any]]] = {kind: [] for kind in KINDS}

    # Selections and other globals first, they decide what the rest apply to.
    for key, value in overrides:
        kind, *path = _split_key(key)
        if kind == 'global':
            globals_[path[0]] = value
        else:
            changes[kind].append((path, value))

    global_ = _build(GlobalConfig, globals_, 'global')

    sections = {}
    for kind, (table, cls) in KINDS.items():
        name = getattr(global_, kind)
        where = f'{table}.{name}'
        data = _inherit(raw.get(table, {}), name, table)
        for path, value in changes[kind]:
            _set_path(data, path, value, where)
        sections[kind] = _build(cls, data, where)

    return Config(global_=global_, **sections)


def from_dict(cls: type, data: dict[str, Any], where: str = '') -> Any:
    "Build section *cls* from a plain dict, as given by to_dict"
    return _build(cls, data, where or cls.__name__)


def _split_key(key: str) -> list[str]:
    "Split override key into [kind or 'global', *path]"
    parts = key.replace('-', '_').split('.')
    head, *path = parts
    global_fields = {f.name for f in dataclasses.fields(GlobalConfig)}
    if head == 'global' and len(path) == 1:
        return parts
    elif head in KINDS and path:
        return parts
    elif head in global_fields and not path:
        return ['global', head]
    raise ConfigError(f'bad override key {key!r}; use global.FIELD, a global field ('
                      f'{", ".join(sorted(global_fields))}), or KIND.FIELD where KIND '
                      f'is one of {", ".join(KINDS)}')


def _inherit(sections: dict[str, Any], name: str, table: str, seen: tuple[str, ...] = ()) -> dict[str, Any]:
    "Section *name* merged onto its bases"
    if name in seen:
        raise ConfigError(f'{table}.{name}: cyclic base: {" -> ".join((*seen, name))}')
    if name not in sections:
        raise ConfigError(f'{table}.{name}: no such section; have {", ".join(sections) or "none"}')
    data = deepcopy(sections[name])
    if not isinstance(data, dict):
        raise ConfigError(f'{table}.{name}: expected a table')
    base = data.pop('base', None)
    if base is None:
        return data
    elif not isinstance(base, str):
        raise ConfigError(f'{table}.{name}.base: expected a section name, got {base!r}')
    return _merge(_inherit(sections, base, table, (*seen, name)), data)


def _merge(base: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    "Merge tables recursively, unless the table changes type"
    merged = dict(base)
    for key, value in data.items():
        if (isinstance(value, dict) and isinstance(merged.get(key), dict) and
                value.get('type', merged[key].get('type')) == merged[key].get('type')):
            value = _merge(merged[key], value)
        merged[key] = value
    return merged


def _set_path(data: dict[str, Any], path: list[str], value: Any, where: str) -> None:
    *parents, last = path
    for key in parents:
        where = f'{where}.{key}'
        data = data.setdefault(key, {})
        if not isinstance(data, dict):
            raise ConfigError(f'{where}: not a table')
    data[last] = value


def _build(cls: type, data: Any, where: str) -> Any:

    if not isinstance(data, dict):
        raise ConfigError(f'{where}: expected a table, got {data!r}')

    data = dict(data)
    type_name = data.pop('type', None)

    if cls in _registries:
        registry = _registries[cls]
        if type_name not in registry:
            raise ConfigError(f'{where}.type: expected one of {", ".join(registry)}, got {type_name!r}')
        cls = registry[type_name]
    elif type_name is not None and type_name != getattr(cls, 'type', None):
        raise ConfigError(f'{where}: unknown key \'type\'')

    fields = {f.name: f for f in dataclasses.fields(cls) if f.init}  # ty: ignore[invalid-argument-type]  # sections are dataclasses
    hints = typing.get_type_hints(cls)

    if (unknown := set(data) - set(fields)):
        raise ConfigError(f'{where}: unknown key(s) {", ".join(sorted(unknown))}; '
                          f'valid keys: {", ".join(fields)}')

    missing = [name for name, f in fields.items()
               if name not in data and f.default is MISSING and f.default_factory is MISSING]
    if missing:
        raise ConfigError(f'{where}: missing key(s) {", ".join(missing)}')

    values = {name: _coerce(hints[name], value, f'{where}.{name}') for name, value in data.items()}

    try:
        return cls(**values)
    except ConfigError as e:
        raise ConfigError(f'{where}: {e}') from None


def _coerce(tp: Any, value: Any, where: str) -> Any:
    "Check and convert TOML *value* to type *tp*"

    origin, args = typing.get_origin(tp), typing.get_args(tp)

    def fail(expected: str):
        return ConfigError(f'{where}: expected {expected}, got {value!r}')

    if origin in (typing.Union, types.UnionType):
        options = [arg for arg in args if arg is not type(None)]
        if len(options) != 1:
            raise TypeError(f'unsupported union {tp}')
        return _coerce(options[0], value, where)
    elif origin is Literal:
        if value not in args:
            raise fail(f'one of {", ".join(map(repr, args))}')
        return value
    elif dataclasses.is_dataclass(tp):
        return _build(tp, value, where)
    elif tp is bool:
        if not isinstance(value, bool):
            raise fail('true or false')
        return value
    elif tp is int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise fail('an integer')
        return value
    elif tp is float:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise fail('a number')
        return float(value)
    elif tp is str:
        if not isinstance(value, str):
            raise fail('a string')
        return value
    elif origin is list:
        if not isinstance(value, list):
            raise fail('an array')
        return [_coerce(args[0], v, f'{where}[{i}]') for i, v in enumerate(value)]
    elif origin is tuple:
        if not isinstance(value, (list, tuple)) or len(value) != len(args):
            raise fail(f'an array of {len(args)}')
        return tuple(_coerce(t, v, f'{where}[{i}]') for i, (t, v) in enumerate(zip(args, value)))
    raise TypeError(f'{where}: unsupported field type {tp}')


###############################################################################
# Serialization                                                               #
###############################################################################

def to_dict(obj: Any) -> dict[str, Any]:
    "Section as a plain dict, with its type if it has one. None is left out."
    data = {'type': obj.type} if hasattr(type(obj), 'type') else {}
    for f in dataclasses.fields(obj):
        if (value := _plain(getattr(obj, f.name))) is not None:
            data[f.name] = value
    return data


def _plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return to_dict(value)
    elif isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


_bare_key = re.compile(r'[A-Za-z0-9_-]+')


def dumps(tables: dict[str, Any], *, header: str = '') -> str:
    "Write nested dicts as TOML. Enough for configs, not a general writer."
    lines = [f'# {line}'.rstrip() for line in header.splitlines()]
    _dump_table(lines, [], tables)
    return '\n'.join(lines).lstrip('\n') + '\n'


def _dump_table(lines: list[str], path: list[str], table: dict[str, Any]) -> None:
    scalars = {k: v for k, v in table.items() if not isinstance(v, dict)}
    subtables = {k: v for k, v in table.items() if isinstance(v, dict)}
    if scalars or not subtables:
        if path:
            lines.extend(['', f'[{".".join(map(_key, path))}]'])
        width = max(map(len, map(_key, scalars)), default=0)
        lines.extend(f'{_key(k):<{width}} = {_value(v)}' for k, v in scalars.items())
    for key, subtable in subtables.items():
        _dump_table(lines, [*path, key], subtable)


def _key(key: str) -> str:
    return key if _bare_key.fullmatch(key) else json.dumps(key)


def _value(value: Any) -> str:
    if isinstance(value, bool):
        return 'true' if value else 'false'
    elif isinstance(value, (int, float)):
        return repr(value)
    elif isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    elif isinstance(value, (list, tuple)):
        return f'[{", ".join(map(_value, value))}]'
    raise TypeError(f'cannot write {value!r} as TOML')


###############################################################################
# Command line                                                                #
###############################################################################

def parse_value(text: str) -> Any:
    "Parse a TOML value, or return *text* as is if it is not one"
    try:
        return tomllib.loads(f'v = {text}')['v']
    except tomllib.TOMLDecodeError:
        return text


def _is_override(key: str) -> bool:
    head = key.replace('-', '_').split('.')[0]
    return ('.' in key or head == 'global' or
            head in {f.name for f in dataclasses.fields(GlobalConfig)})


def parse_args(args: Sequence[str] | None = None,
               *,
               parser: argparse.ArgumentParser | None = None,
               default: str | Path = DEFAULT_PATH) -> tuple[Config, argparse.Namespace]:
    """Parse config overrides --KIND.FIELD=VALUE and --config=FILE from
    *args*, and the rest with *parser*."""

    args = sys.argv[1:] if args is None else list(args)
    parser = argparse.ArgumentParser() if parser is None else parser
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.add_argument('--config', type=Path, default=Path(default), metavar='FILE',
                        help='TOML config file (default: %(default)s)')

    overrides: list[tuple[str, Any]] = []
    rest: list[str] = []
    it = iter(args)
    for arg in it:
        if arg == '--':
            rest.extend((arg, *it))
        elif arg.startswith('--') and _is_override(key := arg[2:].partition('=')[0]):
            _, eq, text = arg.partition('=')
            if not eq:
                if (value := next(it, None)) is None:
                    parser.error(f'{arg}: expected a value')
                text = value
            overrides.append((key, parse_value(text)))
        else:
            rest.append(arg)

    # Load the config before parsing, so --help can show its fields.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--config', type=Path, default=Path(default))
    config_path = pre.parse_known_args(rest)[0].config

    cfg: Config | None = None
    try:
        cfg = load(config_path, overrides)
    except (ConfigError, OSError, tomllib.TOMLDecodeError) as e:
        error = f'{config_path}: {e}'
    else:
        error = None

    parser.epilog = _help(config_path, cfg, error)
    ns = parser.parse_args(rest)

    if cfg is None:
        parser.error(str(error))

    return cfg, ns


def _help(path: Path, cfg: Config | None, error: str | None) -> str:
    lines = ['config overrides, applied to the selected sections of the config file:',
             '  --KIND=NAME          select section NAME of KIND (model, dataset, training, sampler)',
             '  --KIND.FIELD=VALUE   set FIELD of the selected section, VALUE in TOML syntax',
             '  --global.FIELD=VALUE set a global field; --FIELD=VALUE works too',
             '']
    if cfg is None:
        return '\n'.join([*lines, f'error loading config: {error}'])

    with open(path, 'rb') as f:
        raw = tomllib.load(f)

    lines.append(f'sections in {path}:')
    for kind, (table, _) in KINDS.items():
        lines.append(f'  {kind + ":":10s}{", ".join(raw.get(table, {}))}')
    lines.extend(['', 'fields and current values:'])

    def walk(prefix: str, data: dict[str, Any]) -> None:
        for key, value in data.items():
            if isinstance(value, dict):
                walk(f'{prefix}.{key}', value)
            elif key != 'type':
                lines.append(f'  --{prefix}.{key}={_value(value)}')

    walk('global', to_dict(cfg.global_))
    for kind in KINDS:
        walk(kind, to_dict(getattr(cfg, kind)))

    return '\n'.join(lines)
