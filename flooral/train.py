"""Train a flooral model: floorist.train with the flooral model type.

    python -m flooral.train
"""

import sys

from floorist import train
from floorist.train import MODEL_KINDS, ModelKind, sample_segments

from . import config as _config  # Registers the "flooral" model type.


def _build(cfg, *, device=None, dtype=None):
    from .model import model_from_config
    return model_from_config(cfg, device=device, dtype=dtype)


MODEL_KINDS['flooral'] = ModelKind(_build, sample_segments)


def flooral_args(args=None) -> list[str]:
    "*args* (default sys.argv[1:]) with --model=flooral unless a model or a config file is given"
    args = sys.argv[1:] if args is None else list(args)
    chosen = any(a in ('--model', '--config') or a.startswith(('--model=', '--global.model', '--config='))
                 for a in args)
    return args if chosen else ['--model=flooral', *args]


def main(args=None) -> None:
    train.main(flooral_args(args))

if __name__ == '__main__':
    main()
