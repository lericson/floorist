"""Save and load Floorist models in Hugging Face Hub layout.

A model directory holds config.json, the fully resolved config, and
model.safetensors, the weights. from_pretrained() takes such a directory or a
Hub repository id such as lericson/floorist, with an optional subfolder.

To export a trained model.pt:

    python -m floorist.hub --model=floorist --training.model_filename=model.pt OUT_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from floorist import config
from floorist.config import Config, FlooristConfig

if TYPE_CHECKING:
    from floorist.model.model import AutoRegressiveModel

CONFIG_NAME  = 'config.json'
WEIGHTS_NAME = 'model.safetensors'


def save_pretrained(model: torch.nn.Module, cfg: Config, directory: str | Path) -> None:
    from safetensors.torch import save_model
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tables = cfg.to_tables()
    tables['global'].pop('device', None)
    for training in tables['trainings'].values():
        for local in ('model_filename', 'checkpoint_filename', 'init_from', 'resume'):
            training.pop(local, None)
    with open(directory / CONFIG_NAME, 'w') as f:
        json.dump({'format': 'floorist', 'version': 1, 'config': tables}, f, indent=2)
        f.write('\n')
    save_model(model, str(directory / WEIGHTS_NAME))


def from_pretrained(name_or_path: str | Path, *, subfolder: str | None = None,
                    revision: str | None = None, device=None,
                    dtype=None) -> tuple[AutoRegressiveModel, Config]:
    "The model in eval mode and its config, from a directory or a Hub repository id"
    from safetensors.torch import load_model
    from floorist.model.model import model_from_config

    path = Path(name_or_path) / (subfolder or '')
    if path.is_dir():
        config_file, weights_file = path / CONFIG_NAME, path / WEIGHTS_NAME
    else:
        from huggingface_hub import hf_hub_download
        def download(filename: str) -> Path:
            return Path(hf_hub_download(str(name_or_path), filename, subfolder=subfolder,
                                        revision=revision))
        config_file, weights_file = download(CONFIG_NAME), download(WEIGHTS_NAME)

    with open(config_file) as f:
        obj = json.load(f)
    if obj.get('format') != 'floorist':
        raise ValueError(f'{config_file} is not a Floorist config')
    overrides = [] if device is None else [('global.device', str(device))]
    cfg = config.resolve(obj['config'], overrides)
    if not isinstance(cfg.model, FlooristConfig):
        raise ValueError(f'{config_file}: model {cfg.global_.model} is not a Floorist model')

    model = model_from_config(cfg.model, device=cfg.device if device is None else device,
                              dtype=cfg.dtype if dtype is None else dtype)
    load_model(model, str(weights_file), device=str(cfg.device if device is None else device))
    model.eval()
    return model, cfg


def main(args=None) -> None:
    from floorist.model.model import model_from_config
    parser = argparse.ArgumentParser(description='Export training.model_filename to OUT_DIR '
                                     'in Hugging Face Hub layout.')
    parser.add_argument('out_dir', type=Path, metavar='OUT_DIR')
    cfg, ns = config.parse_args(args, parser=parser)
    cfg = cfg.replace(global_={'device': 'cpu'})
    if not isinstance(cfg.model, FlooristConfig):
        parser.error(f'model {cfg.global_.model} is not a Floorist model')
    model = model_from_config(cfg.model, device='cpu', dtype=cfg.dtype)
    model.load_state_dict(torch.load(cfg.training.model_filename, map_location='cpu'), strict=True)
    save_pretrained(model, cfg, ns.out_dir)
    print(f'wrote {ns.out_dir / CONFIG_NAME} and {ns.out_dir / WEIGHTS_NAME}')


if __name__ == '__main__':
    main()
