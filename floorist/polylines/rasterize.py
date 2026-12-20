from math import floor

import numpy as np
from numpy import typing as npt

from .. import stats
from .basic import MPLPathLike, njit, plot_path

coord_types = {'float32', 'float64', 'int32', 'int64'}
pixel_types = {'uint64', 'uint32', 'uint8', 'bool_'}


@njit([f'void({PT}[:, :, :], {CT}, {CT}, {CT}, {CT}, {PT})'
       for CT in coord_types for PT in pixel_types])
def _draw_line_accurate(image, r0, c0, r1, c1, color):

    h, w, _ = image.shape

    def pnt(r, c):
        if (0 <= r < h) and (0 <= c < w):
            image[int(r), int(c)] = color

    pnt(r0, c0)
    pnt(r1, c1)

    dc = c1 - c0
    dr = r1 - r0

    a0 = 1
    a1 = 0
    n = 0
    if r0 < r1:
        a0 = np.ceil(r0)
        a1 = np.floor(r1)
        d = dc / dr
        b = c0 + (a0 - r0)*d
        n = abs(a1 - a0)
    elif r1 < r0:
        a0 = np.ceil(r1)
        a1 = np.floor(r0)
        d = dc / dr
        b = c1 + (a0 - r1)*d
        n = np.abs(a1 - a0)
    if a0 <= a1:
        aa = a = a0
        for i in range(n + 1):
            pnt(aa, b)
            pnt( a, b)
            aa = a
            a += 1
            b += d

    a0 = 1
    a1 = 0
    n = 0
    if c0 < c1:
        a0 = np.ceil(c0)
        a1 = np.floor(c1)
        d = dr / dc
        b = r0 + (a0 - c0)*d
        n = np.abs(a1 - a0)
    elif c1 < c0:
        a0 = np.ceil(c1)
        a1 = np.floor(c0)
        d = dr / dc
        b = r1 + (a0 - c1)*d
        n = np.abs(a1 - a0)

    if a0 <= a1:
        aa = a = a0
        for i in range(n + 1):
            pnt(b, aa, color)
            pnt(b,  a, color)
            aa = a
            a += 1
            b += d


@njit([f'void({PT}[:, :, :], {CT}, {CT}, {CT}, {CT}, {PT})'
       for CT in coord_types for PT in pixel_types])
def _draw_line_bresenham(image, r0, c0, r1, c1, color):
    h, w, _ = image.shape
    f  = 4
    dr = f*abs(r1 - r0)
    dc = f*abs(c1 - c0)
    r, c = f*r0, f*c0
    sr = -1 if r0 > r1 else 1
    sc = -1 if c0 > c1 else 1

    if dr > dc:
        err = dr / 2.0
        while int(r) != int(f*r1):
            if (0 <= r < f*h) and (0 <= c < f*w):
                image[int(r/f), int(c/f)] = color
            r += sr
            err -= dc
            if err < 0:
                c += sc
                err += dr
    else:
        err = dc / 2.0
        while int(c) != int(f*c1):
            if (0 <= r < f*h) and (0 <= c < f*w):
                image[int(r/f), int(c/f)] = color
            c += sc
            err -= dr
            if err < 0:
                r += sr
                err += dc
    if (0 <= r1 < h) and (0 <= c1 < w):
        image[int(r1), int(c1)] = color


RR_ZERO      = 0b00
RR_INTERSECT = 0b01
RR_TERMINAL  = 0b10


@njit([f'void({PT}[:, :], {CT}, {CT}, {PT})'
       for CT in coord_types
       for PT in pixel_types],
      inline='always')
def _or_pixel(rr, r, c, bits):
    H, W = rr.shape
    if (0 <= r < H) and (0 <= c < W):
        rr[int(r), int(c)] |= bits


@njit([f'void({PT}[:, :], {CT}, {CT}, {CT}, {CT})'
       for CT in coord_types for PT in pixel_types])
def _draw_line_careful(rr, r0, c0, r1, c1):
    eps = 1e-9
    H, W = rr.shape
    dr = r1 - r0
    dc = c1 - c0

    step_r = 1 + eps if 0 < dr else -eps
    step_c = 1 + eps if 0 < dc else -eps

    _or_pixel(rr, r0, c0, RR_INTERSECT)

    r, c = r0, c0

    while True:

        rl = np.floor(r) + step_r
        cl = np.floor(c) + step_c

        # find where line from p0 to p1 intersects line (rl, cl) for a constant rl.
        # first line is defined x = p0 + t·v with v = p1 - p0 and scalar 0 <= t <= 1.
        # find cl for intersection,
        #   p0 + t·v = (rl, cl) - p0
        #        t·v = (rl - r0, cl - c0)
        #       t = (rl - r0) / dr
        #       t = (cl - c0) / dc
        # now equate two expr for t, solve for cl
        #  (rl - r0) / dr = (cl - c0) / dc
        #  dc / dr * (rl - r0) + c0 = cl
        rhorz = rl
        thorz = (rl - r0) / dr if dr != 0.0 else np.inf
        chorz = dc * thorz + c0
        # similar argument but let cl be constant and solve for rl.
        cvert = cl
        tvert = (cl - c0) / dc if dc != 0.0 else np.inf
        rvert = dr * tvert + r0

        if 0.0 <= thorz <= 1.0 and thorz < tvert:
            r, c = rhorz, chorz
        elif 0.0 <= tvert <= 1.0:
            r, c = rvert, cvert
        else:
            break

        if floor(r) == floor(r1) and floor(c) == floor(c1):
            break

        _or_pixel(rr, r, c, RR_INTERSECT)

    _or_pixel(rr, r1, c1, RR_TERMINAL)


_draw_line = _draw_line_careful


@njit([f'void({PT}[:, ::1], {CT}[:, :, ::1], bool_)'
       for CT in coord_types for PT in pixel_types])
def _draw_segs(rr, segs, conservative):
    h, w = rr.shape
    for (x0, y0), (x1, y1) in segs:
        c0, r0 = (w*x0 + w/2), (h - (h*y0 + h/2))
        c1, r1 = (w*x1 + w/2), (h - (h*y1 + h/2))
        # Skip lines entirely outside the image, they draw nothing. The line
        # stays within the bounding box of its end points, +1 for rounding.
        if (max(r0, r1) < -1 or h + 1 < min(r0, r1) or
            max(c0, c1) < -1 or w + 1 < min(c0, c1)):
            continue
        #print(f'_draw_line({image.shape, image.dtype = }, {(r0, c0, r1, c1, color) = })')
        _draw_line(rr, r0, c0, r1, c1)


@stats.measure_func
def rasterize_segs(segs: np.ndarray,
                   image_or_shape: tuple[int, ...] | np.ndarray,
                   *,
                   dtype: npt.DTypeLike | None = None,
                   color: float = 0.0,
                   conservative: bool = False) -> np.ndarray:
    "Rasterize *segs* (N, 2, 2) with coordinates in [-0.5, 0.5]."
    #print(f'rasterize_segs({segs, image_or_shape, dtype, color = })')
    if isinstance(image_or_shape, tuple):
        dtype = np.array(color).dtype if dtype is None else dtype
        image = np.ones(image_or_shape, dtype=dtype)
    else:
        image = np.asarray(image_or_shape, dtype=dtype)
    image = np.atleast_3d(image)
    #print(f'_draw_segs({image.shape, image.dtype = }, {(segs, color) = })')
    h, w, c = image.shape
    rr = np.zeros((h, w), dtype=np.uint8)
    _draw_segs(rr, segs, conservative)
    if not conservative:
        image[rr != 0] = color
    else:
        image[(rr & RR_INTERSECT) != 0] = color
    return image


def figure_to_ndarray(fig=None):
    "Turn a matplotlib figure into a 4-channel ndarray"
    from matplotlib import pyplot as plt
    if fig is None:
        fig = plt.gcf()
    fig.canvas.draw()
    buf, (w, h) = fig.canvas.print_to_buffer()
    im = np.frombuffer(buf, dtype=np.uint8)
    im = im.reshape((h, w, 4))
    return im


def rasterize_path_fig(path: MPLPathLike | None) -> np.ndarray:
    "Draw a path and return an RGBA rasterization"
    from matplotlib import pyplot as plt
    fig = plt.gcf()
    fig.clear()
    ax = fig.gca()
    if path is not None:
        plot_path(path, fig=fig, ax=ax)
    else:
        ax.text(0.5, 0.5, 'N/A', transform=ax.transAxes, va='center', ha='center')
    ax.axis('equal')
    return figure_to_ndarray(fig)
