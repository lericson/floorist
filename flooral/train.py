"""Train a flooral model: floorist.train with the flooral model type.

    python -m flooral.train --model=flooral
"""

from floorist import train
from floorist.train import MODEL_KINDS, ModelKind, sample_segments

from . import config as _config  # Registers the "flooral" model type.


def _build(cfg, *, device=None, dtype=None):
    from .model import model_from_config
    return model_from_config(cfg, device=device, dtype=dtype)


MODEL_KINDS['flooral'] = ModelKind(_build, sample_segments)

main = train.main

if __name__ == '__main__':
    main()
