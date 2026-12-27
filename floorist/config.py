"""Configuration of models and training, on top of lisa.config, which has the
TOML machinery and the dataset and sampler sections. Config resolves all four
kinds (model, dataset, training, sampler) from the one config file
(lisa.config.DEFAULT_PATH, config.toml at the repository root).
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Iterable, Sequence, TypeAlias

from lisa import config as _config
from lisa.config import (DEFAULT_PATH, BaseConfig, ConfigError, DatasetConfig, SamplerConfig,
                         _plain, _registered, _registry, dumps, from_dict, parse_value,
                         section, to_dict)
from lisa.types import Modality

__all__ = ['DEFAULT_PATH', 'ConfigError', 'DatasetConfig', 'SamplerConfig', 'dumps', 'from_dict',
           'parse_value', 'section', 'to_dict', 'Config', 'load', 'resolve', 'parse_args']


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

    # At each validation, also sample this many validation batches and log
    # what the loss does not see (floorist.sample_metrics: walls in free
    # space, precision, recall) to val_metrics.csv, next to the validation
    # loss with the occupancy grid blanked. 0 logs only the latter.
    num_metric_batches:   int = 0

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
    dump_parameters:  bool = False
    detect_anomalies: bool = False

    # Initialize the model from these weights (a state dict file), e.g. a
    # pretrained model. Loaded strictly; empty for random initialization.
    init_from:        str  = ''
    # Load only the weights whose names start with this from init_from (e.g.
    # "image_encoder." for another model's image encoder); every such weight
    # of the model must be in the file. Empty loads all of them.
    init_from_prefix: str  = ''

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

    # Clear the window bit of input gridmaps (the no-window ablation)
    mask_windows: bool = False

    image_encoder: ImageEncoderConfig
    decoder:       DecoderConfig

    # From the dataset
    image_shape:      tuple[int, int, int] | None = None
    vertex_grid_size: tuple[int, int] | None = None
    embedding_scale:  tuple[float, float] | None = None

    def __post_init__(self):
        if 'target_segments' not in self.modalities:
            raise ConfigError('modalities must include target_segments')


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
class Config(BaseConfig):
    "A resolved config: the [global] table, and the selected section of each kind"
    kinds = KINDS
    global_class = GlobalConfig

    @classmethod
    def prepare(cls, raw: dict[str, Any]) -> dict[str, Any]:
        return drop_legacy_keys(raw)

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


# Configs written before the restructure (run config.toml files, the Hub
# models' config.json) have options that are gone. LEGACY_KEYS[type] lists, per
# model type, the model and decoder options it had: key -> (value now, default
# then), where the value now is None if any value goes. Sections that have any
# of them are checked: each option's value, or its default then when absent,
# must be the value now, and is dropped; anything else is a model these
# packages no longer define.
Legacy: TypeAlias = dict[str, tuple[Any, Any]]
LEGACY_KEYS: dict[str, tuple[Legacy, Legacy, str]] = {
    'floorist': ({'vertex_embedding':    ('table', 'table'),
                  'vertex_features':     (None, None),
                  'vertex_residual':     (None, None),
                  'canonical_endpoints': (False, False),
                  'canonical_order':     (False, False),
                  'mask_memory':         (False, False),
                  'dicing_factor':       (None, None)},
                 {'layer':               ('rztx', 'rztx'),
                  'rope2d':              (False, False)},
                 'this is a flooral model (python -m flooral...), or needs the code at the '
                 'pre_restructure tag'),
}
LEGACY_TRAINING_KEYS = ('timings_steps',)


def drop_legacy_keys(raw: dict[str, Any]) -> dict[str, Any]:
    "*raw* without the options of LEGACY_KEYS and LEGACY_TRAINING_KEYS"
    def drop(table: dict[str, Any], keys: Legacy, where: str, hint: str) -> dict[str, Any]:
        table = dict(table)
        for key, (now, then) in keys.items():
            present = key in table
            value = table.pop(key, then)
            if now is not None and value != now:
                raise ConfigError(f'{where}.{key} = {value!r}{"" if present else " (absent, its old default)"}: '
                                  f'{hint}')
        return table

    raw = dict(raw)
    if 'models' in raw:
        models = {}
        for name, section_ in raw['models'].items():
            if isinstance(section_, dict) and section_.get('type', 'floorist') in LEGACY_KEYS:
                model_keys, decoder_keys, hint = LEGACY_KEYS[section_.get('type', 'floorist')]
                decoder = section_.get('decoder')
                if not (set(model_keys) & set(section_) or
                        isinstance(decoder, dict) and set(decoder_keys) & set(decoder)):
                    models[name] = section_     # Not an old section
                    continue
                section_ = drop(section_, model_keys, f'models.{name}', hint)
                # An old section without a decoder table had the old defaults.
                if not isinstance(decoder, dict):
                    drop({}, decoder_keys, f'models.{name}.decoder', hint)
                else:
                    section_ = {**section_, 'decoder': drop(section_['decoder'], decoder_keys,
                                                            f'models.{name}.decoder', hint)}
            models[name] = section_
        raw['models'] = models
    if 'trainings' in raw:
        raw['trainings'] = {name: {k: v for k, v in section_.items() if k not in LEGACY_TRAINING_KEYS}
                            if isinstance(section_, dict) else section_
                            for name, section_ in raw['trainings'].items()}
    return raw


def load(path: str | Path | None = None, overrides: Iterable[tuple[str, Any]] = ()) -> Config:
    "Load and resolve config file *path* (default: DEFAULT_PATH), applying (dotted key, value) overrides"
    return _config.load(path, overrides, Config)


def resolve(raw: dict[str, Any], overrides: Iterable[tuple[str, Any]] = ()) -> Config:
    return _config.resolve(raw, overrides, Config)


def parse_args(args: Sequence[str] | None = None,
               *,
               parser: argparse.ArgumentParser | None = None,
               default: str | Path | None = None) -> tuple[Config, argparse.Namespace]:
    return _config.parse_args(args, parser=parser, default=default, cls=Config)
