import numpy as np


def nonjunction_order(segments):
    from ..polylines import break_turns, split_segments
    from .polylines_graph import nonjunction_polylines
    polys = list(nonjunction_polylines(segments))
    # Break at turns and flip so first vertex is closer to origin.
    polys = [sl if np.linalg.norm(sl[0]) < np.linalg.norm(sl[-1]) else sl[::-1]
             for line in polys for sl in break_turns(line)]
    polys = sorted(polys, key=lambda pl: np.linalg.norm(pl[0]))
    return split_segments(polys)


def distance_order(segments):
    from ..polylines import sorted_segments
    segments, _, _ = sorted_segments(segments, np.r_[0.0, 0.0])
    return segments


def vertex_order(segments):
    Ns, Nv, Nc = segments.shape
    return segments[np.lexsort(np.fliplr(segments).reshape(Ns, Nv*Nc).T)]


orderings = {'nonjunction': nonjunction_order,
             'distance': distance_order,
             'vertex': vertex_order}


def order_segments(segments, *, order='vertex'):
    return orderings[order](segments)
