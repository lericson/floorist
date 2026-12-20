from base64 import b64encode
from io import BytesIO
from os import PathLike
from typing import Iterable

import numpy as np
from PIL import Image

palette = np.array([[0.8, 0.8, 0.8],   # 0 unknown
                    [1.0, 1.0, 1.0],   # 1 free
                    [0.3, 0.0, 0.0],   # 2 occupied
                    [0.0, 0.0, 0.0],   # 3 n/a
                    [0.0, 0.0, 0.0],   # 4 n/a (window bit)
                    [0.0, 0.0, 0.0],   # 5 n/a
                    [0.0, 0.8, 0.0]])  # 6 window


def polylines_to_svg_iter(polyline_sets: Iterable[np.ndarray],
                          gridmap: np.ndarray,
                          scale: np.ndarray) -> Iterable[str]:
    scale = np.broadcast_to(scale, (2,))
    x0, y0 = -scale/2
    w, h = scale

    im = Image.fromarray(gridmap, mode='P')
    im.putpalette((255*palette).astype(np.uint8).ravel().tolist())
    with BytesIO() as f:
        im.save(f, optimize=True, format='PNG')
        image_href = 'data:image/png;base64,' + str(b64encode(f.getvalue()), 'ascii')

    svg_xml = ('<svg '
               'xmlns="http://www.w3.org/2000/svg" '
               'xmlns:xlink="http://www.w3.org/1999/xlink" '
               'version="1.1" '
               'viewBox="{} {} {} {}">\n'
               '\n'
               '  <style>\n'
               '    image {{ image-rendering: crisp-edges; }}\n'
               '    polyline {{ stroke: black; stroke-linecap: round; stroke-width: 10;\n'
               '                marker-start: url(#ball); marker-mid: url(#ball); marker-end: url(#ball); }}\n'
               '    polyline.pl0 {{ stroke: hsl(200, 100%, 55%); stroke-width: 13; }}\n'
               '    polyline.pl1 {{ stroke: hsl(  0, 100%, 55%); stroke-width: 10; }}\n'
               '    polyline.pl2 {{ stroke: hsl(140, 100%, 35%); stroke-width:  8; }}\n'
               '  </style>\n'
               '\n'
               '  <defs>\n'
               '    <marker id="ball" viewBox="-200 -200 400 400" markerWidth="300" markerHeight="300" orient="auto">\n'
               '      <circle r="0.6" cx="0" cy="0" stroke="hsl(90, 100%, 70%)" stroke-width="0.4" />\n'
               '    </marker>\n'
               '  </defs>\n'
               '\n')

    im_xml = ('  <foreignObject x="{x}" y="{y}" width="{width}" height="{height}">\n'
              '    <img xmlns="http://www.w3.org/1999/xhtml"\n'
              '         style="width: 100%; height: 100%; image-rendering: crisp-edges;"\n'
              '         src="{href}" />\n'
              '  </foreignObject>\n\n')
    pl_xml  = '  <polyline class="pl{}" points="{}" />\n'
    end_xml = '\n</svg>\n'

    factor = 100.0
    yield svg_xml.format(factor*x0, factor*y0, factor*w, factor*h)
    yield im_xml.format(href=image_href, x=factor*x0, y=factor*y0,
                        width=factor*scale[0], height=factor*scale[1])
    for i, polylines in enumerate(polyline_sets):
        for pl in polylines:
            points = ' '.join('{},{}'.format(x, -y) for x, y in factor*pl)
            yield pl_xml.format(i, points)
    yield end_xml


def write(polyline_sets: Iterable[np.ndarray],
          gridmap: np.ndarray,
          scale: np.ndarray,
          filename: PathLike[str] | str) -> None:
    with open(filename, 'w') as f:
        for p in polylines_to_svg_iter(polyline_sets, gridmap, scale):
            f.write(p)
