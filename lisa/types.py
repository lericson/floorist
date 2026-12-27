from __future__ import annotations

from dataclasses import Field, dataclass, field, fields
from typing import (Any, ClassVar, Collection, Generic, Iterable, Iterator, Literal, Mapping, Protocol, TypeAlias, TypedDict, TypeVar)

import numpy as np
import torch

# Example has methods named torch, which shadow the module in its class scope.
Tensor: TypeAlias = torch.Tensor
Device: TypeAlias = torch.device
DType:  TypeAlias = torch.dtype

Modality: TypeAlias = Literal['context_segments', 'context_gridmap',
                              'target_segments', 'target_gridmap']

# Dataset column that holds each modality
MODALITY_FIELDS: dict[Modality, str] = {'target_segments':  'predict_segments',
                                        'target_gridmap':   'target_gridmap',
                                        'context_segments': 'input_segments',
                                        'context_gridmap':  'gridmap_cells'}


# A row of a dataset (see lisa.dataset), plus nearest_segments if added
class ExampleItem(TypedDict, total=False):
    item_num:         np.integer
    gridmap_cells:    np.ndarray[Any, np.dtype[np.integer]]
    gridmap_origin:   np.ndarray[Any, np.dtype[np.floating]]
    gridmap_rotation: np.floating
    gridmap_rotmat:   np.ndarray[Any, np.dtype[np.floating]]
    gridmap_scale:    np.ndarray[Any, np.dtype[np.floating]]
    input_segments:   np.ndarray[Any, np.dtype[np.floating]]
    nearest_segments: np.ndarray[Any, np.dtype[np.floating]]
    predict_segments: np.ndarray[Any, np.dtype[np.floating]]
    target_gridmap:   np.ndarray[Any, np.dtype[np.integer]]
    scan_points:      np.ndarray[Any, np.dtype[np.floating]]
    scan_position:    np.ndarray[Any, np.dtype[np.floating]]


T = TypeVar('T')


def zip_strict(*iterables: Iterable[T]) -> Iterator[tuple[T, ...]]:
    return zip(*iterables, strict=True)


_ZipMixinT = TypeVar('_ZipMixinT', bound='_ZipMixin')


class _ZipMixin(Protocol):

    _zip_fields: ClassVar[Iterable[str]]
    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]

    @classmethod
    def zip(cls: type[_ZipMixinT], objs: list[_ZipMixin]) -> _ZipMixinT:
        return cls(**{f: [getattr(obj, f) for obj in objs] for f in cls._zip_fields})

    def unzip(self: _ZipMixinT, cls: type[T]) -> Iterable[T]:
        rows = zip_strict(*(getattr(self, f) for f in self._zip_fields))
        return (cls(**{f: val for f, val in zip_strict(self._zip_fields, row)}) for row in rows)


_CopyMixinT = TypeVar('_CopyMixinT', bound='_CopyMixin')


class _CopyMixin(Protocol):

    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]

    def copy(self: _CopyMixinT) -> _CopyMixinT:
        return type(self)(**{f.name: getattr(self, f.name) for f in fields(self)})


def _dataclass_attrs(dc) -> Iterable[tuple[str, Any]]:
    return ((field.name, getattr(dc, field.name)) for field in fields(dc))


ExampleT = TypeVar('ExampleT', bound='Example')

ArrayTypeA = TypeVar('ArrayTypeA', np.ndarray, torch.Tensor)
ArrayTypeB = TypeVar('ArrayTypeB', np.ndarray, torch.Tensor)


@dataclass(kw_only=True)
class Example(Generic[ArrayTypeA]):

    @dataclass(slots=True, kw_only=True)
    class Modalities(_CopyMixin, _ZipMixin, Generic[ArrayTypeB]):
        image:    ArrayTypeB | None = None
        segments: ArrayTypeB | None = None
        sequence: ArrayTypeB | None = None

        _zip_fields: ClassVar[Iterable[str]] = 'image', 'segments'

        def numpy(self: Example.Modalities[Tensor], force: bool = False) -> Example.Modalities[np.ndarray]:
            image    = self.image.numpy(force=force)    if self.image is not None else None
            segments = self.segments.numpy(force=force) if self.segments is not None else None
            sequence = self.sequence.numpy(force=force) if self.sequence is not None else None
            cls = Example.Modalities[np.ndarray]
            return cls(image=image, segments=segments, sequence=sequence)

        def torch(self: Example.Modalities[np.ndarray], device: Device | None = None, dtype: DType | None = None) -> Example.Modalities[Tensor]:
            image    = torch.as_tensor(self.image, device=device)    if self.image is not None else None
            segments = torch.as_tensor(self.segments, device=device, dtype=dtype) if self.segments is not None else None
            sequence = torch.as_tensor(self.sequence, device=device) if self.sequence is not None else None
            cls = Example.Modalities[Tensor]
            return cls(image=image, segments=segments, sequence=sequence)

        @classmethod
        def from_item(cls,
                      item: Mapping[str, ArrayTypeB],
                      *,
                      image_key: str,
                      segments_key: str) -> Example.Modalities[ArrayTypeB]:
            image = item[image_key]       if image_key in item else None
            segments = item[segments_key] if segments_key in item else None
            return cls(image=image, segments=segments)

    def numpy(self: Example[Tensor], force: bool = False) -> Example[np.ndarray]:
        ctx_np = self.context.numpy(force=force)
        tgt_np = self.target.numpy(force=force)
        smp_np = self.sample.numpy(force=force)
        return Example(context=ctx_np, target=tgt_np, sample=smp_np)

    def torch(self: Example[np.ndarray], device: Device | None = None, dtype: DType | None = None) -> Example[Tensor]:
        ctx_th = self.context.torch(device=device, dtype=dtype)
        tgt_th = self.target.torch(device=device, dtype=dtype)
        smp_th = self.sample.torch(device=device, dtype=dtype)
        return Example(context=ctx_th, target=tgt_th, sample=smp_th)

    @classmethod
    def from_item(cls, item: dict[str, ArrayTypeA]) -> Example[ArrayTypeA]:

        ctx_image_field = MODALITY_FIELDS['context_gridmap']
        ctx_segs_field  = MODALITY_FIELDS['context_segments']
        ctx = cls.Modalities.from_item(item, image_key=ctx_image_field, segments_key=ctx_segs_field)

        tgt_image_field = MODALITY_FIELDS['target_gridmap']
        tgt_segs_field  = MODALITY_FIELDS['target_segments']
        tgt = cls.Modalities.from_item(item, image_key=tgt_image_field, segments_key=tgt_segs_field)

        return cls(context=ctx, target=tgt)

    context: Example.Modalities[ArrayTypeA] = field(default_factory=Modalities)
    target:  Example.Modalities[ArrayTypeA] = field(default_factory=Modalities)
    sample:  Example.Modalities[ArrayTypeA] = field(default_factory=Modalities)


def _getattr_many(objs: Iterable[object], attr: str):
    return [getattr(obj, attr) for obj in objs]


@dataclass(kw_only=True)
class Batch(Generic[ArrayTypeA]):

    @dataclass(slots=True, kw_only=True)
    class Modalities(_CopyMixin, _ZipMixin, Generic[ArrayTypeB]):
        image:    list[ArrayTypeB]
        segments: list[ArrayTypeB]
        sequence: list[ArrayTypeB] | None = None

        _zip_fields = 'image', 'segments'

    @classmethod
    def from_examples(cls: type[Batch[ArrayTypeA]], examples: Collection[ExampleT]) -> Batch[ArrayTypeA]:
        return cls(contexts=cls.Modalities.zip(_getattr_many(examples, 'context')),
                   targets=cls.Modalities.zip(_getattr_many(examples, 'target')))

    def unzip(self) -> Iterable[Example[ArrayTypeA]]:
        cols = {'context': self.contexts.unzip(cls=Example.Modalities[ArrayTypeA]),
                'target': self.targets.unzip(cls=Example.Modalities[ArrayTypeA])}
        rows = zip_strict(*cols.values())
        return (Example(**{field: val for field, val in zip(cols, row, strict=True)}) for row in rows)

    contexts: Batch.Modalities[ArrayTypeA]
    targets:  Batch.Modalities[ArrayTypeA]


@dataclass(kw_only=True, frozen=True, slots=True)
class Loss:
    nll:      torch.Tensor
    accuracy: torch.Tensor
    # Per target token, flattened over the batch (detached): its loss in the
    # unit of nll, its position in its sequence (0 is the first token after
    # START) and its id. None from losses that are not over token sequences.
    token_nll: torch.Tensor | None = None
    token_pos: torch.Tensor | None = None
    token_ids: torch.Tensor | None = None
