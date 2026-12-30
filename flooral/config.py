"""Flooral's model config: models of type "flooral" in config.toml.

Importing this module registers the type with floorist.config, whose Config
then resolves flooral models like any other.
"""

from __future__ import annotations

from floorist.config import LEGACY_KEYS, ConfigError, ImageEncoderConfig, ModelConfig
from lisa.config import _registered, section


@section
class FlooralDecoderConfig:
    num_layers:      int
    nhead:           int
    activation:      str
    dim_feedforward: int
    dropout:         float


@_registered('flooral')
@section
class FlooralConfig(ModelConfig):
    """Floorist's architecture with these changes:

    - Each segment's endpoint with the smaller vertex key first, and segments
      sorted by their endpoints' keys, where a vertex's key is its rank along
      a square spiral out from the robot (ring by ring, each walked
      counter-clockwise), so consecutive segments are mostly neighbours. The data's segments
      are in distance order computed before quantization, and the training
      jitter rotates and flips endpoints without re-sorting them; Floorist
      spends a good part of its loss on orders it cannot see.
    - Vertex embeddings and the output projection's vertex rows are a learned
      linear map of Fourier features of the vertex's row, column, distance
      from the robot and dicing phase, plus a per-vertex residual.
    - A pre-norm decoder with a gate per sublayer.
    - The context's padding is masked out of cross-attention, and its STOP
      token is embedded with the number of segments.
    """

    embed_dim: int

    # Share embeddings of context and target tokens
    shared_segment_embedding: bool

    # Maximum number of segments in embedding
    max_num_segments_embed: int

    # Initialize the decoder's and the ViT's gates at zero
    re_zero: bool

    # A learned per-vertex residual on top of the Fourier vertex features (in
    # the input, context and output tables). Off, the tables are a linear map
    # of the features only: 22.5 M fewer parameters at the paper size.
    per_vertex_residual: bool = True

    # How context and target walls are serialized: 'spiral' (canonical
    # endpoints, sorted by square-spiral rank), or 'data' (as the dataset gives
    # them, Floorist's distance order; for the order ablation).
    segment_order: str = 'spiral'
    sliced_tensors: bool = True

    # Clear the window bit of input gridmaps
    mask_windows: bool = False

    image_encoder: ImageEncoderConfig
    decoder:       FlooralDecoderConfig

    # From the dataset
    image_shape:      tuple[int, int, int] | None = None
    vertex_grid_size: tuple[int, int] | None = None
    embedding_scale:  tuple[float, float] | None = None
    dicing_factor:    int | None = None

    def __post_init__(self):
        if 'target_segments' not in self.modalities:
            raise ConfigError('modalities must include target_segments')
        if self.segment_order not in ('spiral', 'data'):
            raise ConfigError(f"segment_order must be 'spiral' or 'data', not {self.segment_order!r}")


# Flooral's options before it was its own package, as floorist.config.LEGACY_KEYS.
# Runs trained then without canonical_order (such as the night run) have no
# canonical_order key, and fail here: their weights load, but they were trained
# on another token order.
LEGACY_KEYS['flooral'] = ({'vertex_embedding':    ('fourier', 'table'),
                           'vertex_features':     (['row', 'col', 'radius', 'dice'], ['row', 'col', 'radius', 'dice']),
                           'vertex_residual':     (True, True),
                           'canonical_endpoints': (True, False),
                           'canonical_order':     (True, False),
                           'mask_memory':         (True, False)},
                          {'layer':               ('prenorm', 'rztx'),
                           'rope2d':              (False, False)},
                          'not the flooral model; the code at the pre_restructure tag has its variants')
