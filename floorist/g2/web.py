from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Semaphore
from typing import Awaitable, Callable, TypeVar

import numpy as np
import torch
from flask import Flask, request, make_response
from flask.typing import ResponseReturnValue, RouteCallable

from .. import figcon
from ..lisa.occupancy_grid import OccupancyGrid
from ..types import Batch, Example
from .model import model_from_config
from .sample import sample

static_dirname = 'static'
app = Flask(__name__, static_url_path='', static_folder=static_dirname)
app.add_url_rule('/', endpoint='index', view_func=lambda: app.send_static_file('index.html'))

map_path = Path(app.root_path) / static_dirname

model = None

symbols = {b'*'[0]: OccupancyGrid.UNKNOWN,
           b'@'[0]: OccupancyGrid.OCCUPIED,
           b' '[0]: OccupancyGrid.FREE,
           b'W'[0]: OccupancyGrid.WINDOW}

symbol_lut = np.full(255, 255, dtype=np.uint8)
symbol_lut[list(symbols.keys())] = list(symbols.values())


def recover_segments(ogm_cells: torch.Tensor) -> torch.Tensor:
    from config import dataset_scale, device, dtype

    from .annotate_ms import (LocatedGrid, dedupe, dice_grid, order_segments,
                              recover_all, sort_vertices, split_along)
    ogm_cells     = ogm_cells.clone()
    ogm_scale     = torch.as_tensor(np.broadcast_to(dataset_scale, (2,)))
    ogm_scale_th  = torch.as_tensor(ogm_scale/2.0, dtype=dtype, device=device)
    recovered = recover_all(ogm_cells[None], ogm_scale_th)[0]

    lg = LocatedGrid([],
                     origin_xy=np.r_[0.0, 0.0],
                     scale_xy=ogm_scale,
                     scale_ij=ogm_cells.shape)

    sort_vertices(recovered)
    recovered = lg.xy(lg.ij(recovered, dtype=np.int64, floor=True))
    recovered = dedupe(recovered)
    recovered = split_along(recovered, dice_grid)
    recovered = split_along(recovered, recovered)
    recovered = order_segments(recovered, order='distance')

    return torch.as_tensor(recovered, dtype=dtype, device=device)


T_route = TypeVar('T_route', bound=RouteCallable)
def one_at_a_time(f: RouteCallable) -> Callable[..., Awaitable[ResponseReturnValue]]:
    sem = Semaphore()
    async def wrapper(*args, **kwds) -> ResponseReturnValue:
        with sem:
            rv = f(*args, **kwds)
            if isinstance(rv, Awaitable):
                return await rv
            else:
                return rv
    return wrapper


@app.route('/generate.json', methods=['GET', 'POST'])
@one_at_a_time
def generate() -> ResponseReturnValue:

    assert request.json is not None

    lines = bytes(request.json['tiles'], 'ascii').splitlines()

    assert lines[0] == b'TILE MAP'

    from config import device, dtype

    top_p = np.clip(float(request.args.get('top_p', 1.0)), 0.0, 1.0)
    temp  = np.clip(float(request.args.get('temp', 1.0)), 1e-4, 100.0)

    image_np = symbol_lut[np.array([list(row) for row in lines[1:]])]
    image_th = torch.as_tensor(image_np).to(device=device, dtype=torch.uint8)
    segments_th = recover_segments(image_th)
    #segments_th = torch.empty(0, 2, 2).to(device=device, dtype=dtype)
    sequence_th = torch.empty(0).to(device=device, dtype=dtype)

    ex = Example(context=Example.Modalities(image=image_th,
                                            segments=segments_th,
                                            sequence=sequence_th))
    batch = Batch[torch.Tensor].from_examples([ex])

    with torch.no_grad():
        #segments = (torch.rand((300, 2, 2)) - 0.5)*15.0
        [segments] = sample(model, batch.contexts, top_p=top_p, temp=temp)

    return {'recovered': segments_list(segments_th, kind='recovered'),
            'walls':     segments_list(segments, kind='predicted')}


@app.route('/config.json')
def config() -> ResponseReturnValue:
    from config import dataset_scale, image_shape

    from ..lisa.sampler import lidar_from_config
    lidar = lidar_from_config()
    H, W, _ = image_shape
    H_per_s, W_per_s = dataset_scale
    return {'H': H,
            'W': W,
            'H_per_s': H_per_s*1000,
            'W_per_s': W_per_s*1000,
            'maps': [f.name for f in map_path.glob('*.svg')],
            'lidar': {'numRays': lidar.num_points,
                      'range': lidar.r_max*1000,
                      'angleStart': -np.pi,
                      'angleEnd': +np.pi}}


def segments_list(segments: torch.Tensor, kind: str) -> list[dict]:
    segments = 1000.0*segments
    segments[..., 1] *= -1
    segments_list = segments.cpu().numpy().tolist()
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

    figcon.autoload()

    figcon.setdefault('debug', True)
    figcon.setdefault('host', '127.0.0.1')
    figcon.setdefault('port', 8000)

    figcon.update_from_args(r"""
    device                  DEV  train on CUDA or CPU.
    dtype                   DT   dtype name
    image_encoder           M    model of image encoder
    embed_dim               N    embedding size
    image_format            DIM  image format specification
    re_zero                 Y/N  use rezero for transformer decoder and mlp mixer
    debug                   Y/N  Debug mode on/off
    host                    HOST Bind to HOST
    port                    HOST Bind to PORT
    """.strip().splitlines(), args=args)

    figcon.dump()

    import config

    if isinstance(config.device, str):
         config.device = torch.device(config.device)

    if isinstance(config.dtype, str):
        config.dtype  = getattr(torch, config.dtype)

    from config import debug, device, host, model_filename, port
    global model
    model = model_from_config()
    model.eval()
    model.load_state_dict(torch.load(model_filename, map_location=device), strict=True)

    app.run(host=host, port=port, debug=debug)


if __name__ == '__main__':
    main()
