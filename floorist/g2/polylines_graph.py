import numpy as np
from ..polylines import njit


def segments_to_adjmat(segments):
    num_segs, num_verts_seg, num_coods_vert = segments.shape
    vert_coords, edges = np.unique(segments.reshape(-1, num_coods_vert),
                                   return_inverse=True,
                                   axis=0)
    edges = edges.reshape(num_segs, num_verts_seg)
    # NOTE num_verts is generally smaller than num_segs*num_verts_seg, since it
    # is only unique vertices.
    num_verts = vert_coords.shape[0]

    adjmat = np.zeros((num_verts, num_verts), dtype=np.bool_)
    adjmat[edges[:, 0], edges[:, 1]]  = True
    adjmat[edges[:, 1], edges[:, 0]]  = True

    return vert_coords, adjmat


def nonjunction_polylines(segments):

    vert_coords, adjmat = segments_to_adjmat(segments)
    num_verts = vert_coords.shape[0]
    vertnums = np.arange(num_verts)

    degree = adjmat.sum(axis=0)

    dists = np.linalg.norm(vert_coords, axis=-1)

    while np.any(adjmat):

        remain = 0 < degree
        vert = vertnums[remain][np.argmin(dists[remain])]

        line = []

        while True:

            line.append(vert)

            if 1 < degree[vert] and 1 < len(line):
                break

            nbrs = adjmat[vert]
            if np.count_nonzero(nbrs) == 0:
                break

            vert_ = vertnums[nbrs][np.argmin(dists[nbrs])]
            adjmat[vert, vert_] = False
            adjmat[vert_, vert] = False
            degree[vert]  -= 1
            degree[vert_] -= 1
            vert = vert_

        yield vert_coords[line]


@(lambda f: f())
def _selftest():


    v00, v10, v20, v30, v40, v50 = np.linspace([0.0, 0.0], [1.0, 0.0], 6)
    v01, v11, v21, v31, v41, v51 = np.linspace([0.0, 1.0], [1.0, 1.0], 6)

    segments = np.array([[v00, v10],
                         [v10, v20],
                         [v20, v30],
                         [v30, v40],
                         [v40, v50],
                         [v10, v01],
                         [v01, v11],
                         [v11, v21],
                         [v21, v31],
                         [v31, v41],
                         ])
    nonjunction_polylines(segments)
