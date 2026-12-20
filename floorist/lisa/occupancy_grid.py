from warnings import warn

import numpy as np

from .. import stats
from ..polylines import njit, rasterize_segs
from .distgrid import dilate2d
from .located_grid import LocatedGrid


class OccupancyGrid(LocatedGrid):
    UNKNOWN = 0
    FREE, OCCUPIED, WINDOW_BIT, UNKNOWN_XP, FRONTIER, PREDICTED = 1 << np.arange(6)
    WINDOW = OCCUPIED | WINDOW_BIT
    values  = UNKNOWN, FREE, OCCUPIED, WINDOW, UNKNOWN_XP, FRONTIER, PREDICTED
    vmin, vmax = min(values), max(values)
    colormap = ['gray',    # 0 = unknown
                'white',   # 1 = free
                'blue',    # 2 = occupied
                'red',     # 3 = free | occupied
                'red',     # 4 = windowish
                'red',     # 5 = windowish | free
                'turquoise',  # 6 = window
                'red',     # 7 = free | occupied | windowish
                'gray',    # 8 = unknown (explicit)
                'red',     # 9
                'red',     # 10
                'red',     # 11
                'red',     # 12
                'red',     # 13
                'red',     # 14
                'red',     # 15
                'pink',    # 16 = frontier
                'red',     # 17
                'red',     # 18
                'red',     # 19
                'red',     # 20
                'red',     # 21
                'red',     # 22
                'red',     # 23
                'red',     # 24
                'red',     # 25
                'red',     # 26
                'red',     # 27
                'red',     # 28
                'red',     # 29
                'red',     # 30
                'red',     # 31
                'orange']  # 32 = predicted

    def ascii_bitmap(self):
        chars = '· #?@'
        return ''.join(' '.join(chars[c] for c in r) + '\n' for r in self)

    def imshow(self, *a, **kw):
        if 'cmap' not in kw:
            kw['cmap'] = self.get_cmap()
        kw.setdefault('vmin', self.vmin)
        kw.setdefault('vmax', self.vmax)
        return super().imshow(*a, **kw)

    def get_cmap(self):
        from matplotlib.colors import ListedColormap
        return ListedColormap(self.colormap, name='occupancy_grid_colormap')


@njit
def lidar_histogram_mode(points, hits, nbins=360*10, min_npoints=2, k=1):
    """Compute angle histogram of consequent hits and find the argmax.

    Note: Assumes *points* and *hits* are in order from a LIDAR sweep.
    """

    consequent_hits = hits[1:] & hits[:-1]

    if np.count_nonzero(consequent_hits) < min_npoints:
        return 0.0

    diff = (points[1:] - points[:-1])[consequent_hits]

    angles  = np.arctan2(diff[:, 1], diff[:, 0])
    angles /= np.pi/2
    angles -= np.floor(angles)
    angles *= nbins - 1
    angles += 0.5
    angles  = angles.astype(np.int32)

    bincounts = np.bincount(angles, minlength=nbins)
    assert len(bincounts) == nbins

    i = bincounts.argmax()
    bvals = np.arange(i - k, i + k + 1)
    binds = bvals % len(bincounts)

    weights  = bincounts[binds].astype(np.float64)
    weights /= np.sum(weights)

    theta  = np.sum(bvals*weights)
    theta *= np.pi/2/nbins

    assert np.isfinite(theta)

    return theta


def icp_pixel_coords(points, max_iters=50, convergence=1e-8, min_inliers=10):
    "Estimate transformation of points to nearest pixel coordinates"

    grid = OccupancyGrid([],
                         origin_xy=np.r_[0.0, 0.0],
                         scale_xy=ogm_scale,
                         scale_ij=ogm_shape)

    pixel_ratio = np.linalg.norm(grid.scale_xy) / np.linalg.norm(grid.scale_ij)
    max_dist = 0.3*pixel_ratio
    #max_dist = np.inf

    inp_orig = points
    ref = grid.xy(grid.ij(inp_orig, dtype=np.int64, floor=True))

    R = np.eye(2)
    t = np.r_[0.0, 0.0]
    # inp is inp_orig under current transformation (R, t)
    inp = inp_orig.copy()

    for i in range(max_iters):
        #ref = np.unique(ref, axis=0)

        if 'precomputed correspondences':
            dists = np.linalg.norm(ref - inp, axis=-1)
            inp_inlier_inds = ref_inlier_inds = dists < max_dist

        elif not 'euclidean correspondences':
            dists = np.linalg.norm(ref[None] - inp[:, None], axis=-1)
            # For each reference point, which is the nearest input point.
            corrs = np.argmin(dists, axis=0)
            dists_corrs = dists[corrs, np.arange(len(ref))]
            ref_inlier_inds, = np.nonzero(dists_corrs < max_dist)
            inp_inlier_inds = corrs[ref_inlier_inds]

        if np.count_nonzero(ref_inlier_inds) < min_inliers:
            warn(f'no inliers, stopped at iteration {i}')
            return R, t

        inp_inliers = inp[inp_inlier_inds]
        ref_inliers = ref[ref_inlier_inds]
        inp_mean = inp_inliers.mean(axis=0)
        ref_mean = ref_inliers.mean(axis=0)

        covmat = (inp_inliers - inp_mean).T @ (ref_inliers - ref_mean)
        #covmat = inp_inliers.T @ (ref_inliers - ref_mean) - inp_mean.T @ (ref_inliers - ref_mean)
        #covmat = (inp_inliers.T @ ref_inliers - inp_inliers.T @ ref_mean) + (inp_mean.T @ ref_mean - inp_mean.T @ ref_inliers)
        #covmat = inp_inliers.T @ ref_inliers - inp_inliers.T @ ref_mean + inp_mean.T @ ref_mean - inp_mean.T @ ref_inliers
        u, s, vh = np.linalg.svd(covmat)
        dR = u @ vh
        R = dR.T @ R
        dt = ref_mean - R @ inp_mean
        t += dt
        inp = inp_orig @ R.T + t

        dR_res = np.linalg.norm(dR - np.eye(2))
        dt_res = np.linalg.norm(dt)
        if max(dR_res, dt_res) < convergence:
            break

        # TODO Convergence criterion on dR, dt

    return R, t


@stats.measure_func
def recover_axis_alignment(points, hits):
    theta = lidar_histogram_mode(points, hits)
    assert np.isfinite(theta)
    rotmat = np.array([[ np.cos(theta), np.sin(theta)],
                       [-np.sin(theta), np.cos(theta)]])
    return rotmat


def apply_transform_inplace(x, W, b):
    x -= b
    # Same as np.dot(x, W.T, out=x) but much faster for x.ndim > 2.
    x2 = x.reshape(-1, x.shape[-1])
    assert np.shares_memory(x, x2)
    x2[...] = x2 @ W.T


#def apply_transform(x, W, b):
#    return _apply_transform(x.reshape(-1, 2), W, b).reshape(x.shape)


@stats.measure_func
def render_gridmap(scans,
                   wall_points,
                   window_points,
                   *,
                   scale,
                   shape,
                   cells=None,
                   origin=None,
                   rotmat='recover',
                   dilation=0,
                   recover_axes=None,
                   conservative=False):

    h, w = shape
    last_scan = scans[-1] if scans else None

    if origin is None:
        origin = last_scan.position

    if recover_axes is not None:
        warn("recover_axes has been replaced by rotmat='recover' and rotmat='eye'", DeprecationWarning)
        if not (isinstance(rotmat, str) and rotmat == 'recover'):
            raise ValueError('cannot specify both recover_axes and rotmat')
        rotmat = 'recover' if recover_axes else 'eye'

    if isinstance(rotmat, str):
        if rotmat == 'recover':
            rotmat = recover_axis_alignment(last_scan.points, last_scan.hits).T
        elif rotmat == 'eye':
            rotmat = np.eye(2)

    if cells is None:
        cells = np.full((h, w), OccupancyGrid.UNKNOWN, dtype=np.uint8)

    grid = OccupancyGrid(cells,
                         origin_xy=origin,
                         rotmat_xy=rotmat,
                         scale_xy=scale)

    # Rasterize the rays of all scans in one go, they all get the same color.
    if scans:
        rays = np.concatenate([scan.rays for scan in scans])
        #rays      = (rays - grid.origin_xy) @ grid.norm_trans_xy.T
        apply_transform_inplace(rays, grid.norm_trans_xy, grid.origin_xy)
        rasterize_segs(rays, grid, color=np.uint8(OccupancyGrid.FREE), conservative=conservative)

    types_points = [(OccupancyGrid.OCCUPIED, wall_points),
                    (OccupancyGrid.WINDOW,   window_points)]

    for ogv_val, points in types_points:
        if len(points) == 0:
            continue
        points_norm  = (points - grid.origin_xy) @ grid.norm_trans_xy.T
        points_image = points_norm @ grid.ij_trans_norm.T + grid.origin_ij
        ijs  = points_image.astype(np.int32)
        I, J = ijs[:, 0], ijs[:, 1]
        sel  = (0 <= I) & (I < h) & (0 <= J) & (J < w)
        grid[I[sel], J[sel]] = ogv_val

    # Dilate occupancy states using fmax() in a separate copy of the grid,
    # then copy back only the occupied states after dilation. This way,
    # only occupied states are dilated (free states would also be
    # dilated otherwise).
    if 0 < dilation:
        dilated = grid
        for i in range(dilation):
            dilated = dilate2d(dilated, func=np.fmax)
            dilated = dilate2d(dilated, func=np.fmax)
        mask = dilated & OccupancyGrid.OCCUPIED
        grid[mask] = dilated[mask]

    return grid


if __name__ == "__main__":
    from .lidar import LIDAR, lidar_scan
    walls = np.array([[[4.5, 0.0], [0.0, 4.5]]])
    lidar = LIDAR(num_points=1_000, r_max=5.0)
    scan = lidar_scan(lidar, walls, 0.0, 0.0)
    g = render_gridmap([scan], scan.points[scan.hits], scan.points[:0], scale=(10, 10), shape=(20, 20))
    #g = np.array([[0, 0, 0, 2],
    #              [0, 1, 1, 2],
    #              [0, 1, 1, 2],
    #              [0, 2, 2, 2]])
    #g = OccupancyGrid(g, origin_xy=np.r_[0.0, 0.0], scale_xy=np.r_[1.0, 1.0])
    print(g.ascii_bitmap())
