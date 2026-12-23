from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from functools import wraps
from pathlib import Path
from threading import Lock
from typing import Callable

import numpy as np
import torch
from flask import Flask, request, make_response
from flask.typing import ResponseReturnValue

from ..config import Config, FlooristConfig, parse_args
from ..lisa.occupancy_grid import OccupancyGrid
from ..predict import predict, visible_segments
from .model import model_from_config

static_dirname = 'static'
app = Flask(__name__, static_url_path='', static_folder=static_dirname)
app.add_url_rule('/', endpoint='index', view_func=lambda: app.send_static_file('index.html'))

map_path = Path(app.root_path) / static_dirname

model = None
cfg: Config

symbols = {b'*'[0]: OccupancyGrid.UNKNOWN,
           b'@'[0]: OccupancyGrid.OCCUPIED,
           b' '[0]: OccupancyGrid.FREE,
           b'W'[0]: OccupancyGrid.WINDOW}

symbol_lut = np.full(255, 255, dtype=np.uint8)
symbol_lut[list(symbols.keys())] = list(symbols.values())


def one_at_a_time(f: Callable[..., ResponseReturnValue]) -> Callable[..., ResponseReturnValue]:
    "Run *f* for one request at a time; the model is not shared between requests"
    lock = Lock()
    @wraps(f)
    def wrapper(*args, **kwds) -> ResponseReturnValue:
        with lock:
            return f(*args, **kwds)
    return wrapper


@app.route('/generate.json', methods=['GET', 'POST'])
@one_at_a_time
def generate() -> ResponseReturnValue:

    assert request.json is not None

    lines = bytes(request.json['tiles'], 'ascii').splitlines()

    assert lines[0] == b'TILE MAP'


    top_p = np.clip(float(request.args.get('top_p', 1.0)), 0.0, 1.0)
    temp  = np.clip(float(request.args.get('temp', 1.0)), 1e-4, 100.0)

    image_np = symbol_lut[np.array([list(row) for row in lines[1:]])]
    visible  = visible_segments(image_np, cfg)
    [walls]  = predict(model, cfg, image_np, visible, top_p=top_p, temp=temp)

    return {'recovered': segments_list(visible, kind='recovered'),
            'walls':     segments_list(walls, kind='predicted')}


@app.route('/config.json')
def config_json() -> ResponseReturnValue:
    from ..lisa.sampler import lidar_from_config
    lidar = lidar_from_config(cfg.sampler)
    H, W, _ = cfg.dataset.image_shape
    H_per_s, W_per_s = cfg.dataset.dataset_scale
    return {'H': H,
            'W': W,
            'H_per_s': H_per_s*1000,
            'W_per_s': W_per_s*1000,
            'maps': [f.name for f in map_path.glob('*.svg')],
            'lidar': {'numRays': lidar.num_points,
                      'range': lidar.r_max*1000,
                      'angleStart': -np.pi,
                      'angleEnd': +np.pi}}


def segments_list(segments: np.ndarray, kind: str) -> list[dict]:
    segments = 1000.0*np.asarray(segments, dtype=np.float64)
    segments[..., 1] *= -1
    segments_list = segments.tolist()
    return [asdict(Segment.from_seq(row, kind=kind)) for row in segments_list]


@dataclass
class Vertex:
    x: float
    y: float


@dataclass
class Segment:
    start: Vertex
    end: Vertex
    kind: str

    @classmethod
    def from_seq(cls, row, kind: str) -> Segment:
        ((x0, y0), (x1, y1)) = row
        return cls(start=Vertex(x0, y0), end=Vertex(x1, y1), kind=kind)


@app.before_request
def allow_options():
    if request.method == 'OPTIONS':
        response = make_response('', 200)
        response.headers['Access-Control-Allow-Origin'] = '*'
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type,Authorization'
        response.headers['Access-Control-Allow-Methods'] = 'GET,PUT,POST,DELETE,OPTIONS'
        return response


@app.after_request
def add_cors(response):
    if request.method != 'OPTIONS':
        response.headers['Access-Control-Allow-Origin'] = '*'
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type,Authorization'
        response.headers['Access-Control-Allow-Methods'] = 'GET,PUT,POST,DELETE,OPTIONS'
    return response


def main(args=None) -> None:

    parser = argparse.ArgumentParser(description='Serve an interactive demo of the model '
                                     'in training.model_filename.')
    parser.add_argument('--debug', action=argparse.BooleanOptionalAction, default=True,
                        help='Flask debug mode')
    parser.add_argument('--host', default='127.0.0.1', help='bind to HOST')
    parser.add_argument('--port', default=8000, type=int, help='bind to PORT')

    global cfg, model
    cfg, ns = parse_args(args, parser=parser)
    print(cfg.dumps())

    if not isinstance(cfg.model, FlooristConfig):
        parser.error(f'model {cfg.global_.model} is not a floorist model')

    model = model_from_config(cfg.model, device=cfg.device, dtype=cfg.dtype)
    model.eval()
    model.load_state_dict(torch.load(cfg.training.model_filename, map_location=cfg.device), strict=True)

    app.run(host=ns.host, port=ns.port, debug=ns.debug)


if __name__ == '__main__':
    main()
