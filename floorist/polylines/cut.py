import numpy as np

from .basic import sort_vertices
from .basic import rowwise_difference
from .intersect import split_along


def cutting_segments(segments, cut_length=2e-4):
    "Generate an infinitesimal perpendicular segment at vertex"
    verts = segments.reshape(-1, 2)
    cut_segs = np.stack((verts, verts), axis=1)
    dirs = segments[:, 1] - segments[:, 0]
    normal  = np.stack((dirs[..., 1], -dirs[..., 0]), axis=-1)
    normal /= np.linalg.norm(normal, keepdims=True, axis=-1)
    cut_segs[0::2, 0, :] -= normal*cut_length/2
    cut_segs[1::2, 0, :] -= normal*cut_length/2
    cut_segs[0::2, 1, :] += normal*cut_length/2
    cut_segs[1::2, 1, :] += normal*cut_length/2
    return cut_segs


def cut_segments(segs, remove):
    remove = split_along(remove, cutting_segments(segs))
    segs = split_along(segs, cutting_segments(remove))
    sort_vertices(segs)
    sort_vertices(remove)
    return rowwise_difference(segs, remove)
