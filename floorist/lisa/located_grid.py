from warnings import warn

import numpy as np


class LocatedGrid(np.ndarray):
    """Array as an *ij grid* where each cell is at some *xy location* in space.

    Coordinate transformations are defined relative to a "norm" coordinate
    system, a unit square with its center at the origin.
    """

    def __new__(cls, arr, center_xy=None, origin_xy=None, rotmat_xy=None,
                scale_xy=None, scale_ij=None, ttype=np.float_):

        if origin_xy is not None and center_xy is not None:
            raise ValueError('must not pass origin_xy and center_xy')

        if center_xy is not None:
            origin_xy = center_xy

        if rotmat_xy is None:
            rotmat_xy = np.eye(2)

        if origin_xy is not None and scale_xy is None:
            raise ValueError('must pass scale_xy if origin_xy is given')

        if scale_xy.shape != origin_xy.shape:
            raise ValueError('origin_xy and scale_xy must have same shape')

        obj           = np.asarray(arr).view(cls)
        obj.origin_xy = origin_xy
        obj.rotmat_xy = rotmat_xy
        obj.scale_xy  = scale_xy
        obj.scale_ij  = scale_ij
        obj.ttype     = ttype

        obj.__array_finalize__(obj)

        return obj

    @property
    def scale_ij_or_shape(self):
        if self.scale_ij is not None:
            return self.scale_ij
        elif self.ndim == 2:
            return self.shape
        else:
            raise ValueError('not a 2-dimensional, and no scale_ij given')

    @property
    def center_xy(self):
        return self.origin_xy

    @property
    def rotation_xy(self):
        x, y = self.rotmat_xy[0]
        return np.arctan2(y, x)

    def unit_pose(self):
        other = self.copy()
        other.rotmat_xy = np.eye(2)
        other.origin_xy = np.r_[0.0, 0.0]
        other.recompute_transformations()
        return other

    @property
    def extent_xy(self):
        h, w = self.scale_ij_or_shape
        corners_ij = np.array([(0, 0), (h, 0), (h, w), (0, w)])
        corners_xy = self.xy(corners_ij, compensate_subpixel=False)
        xmin, ymin = corners_xy.min(axis=0)
        xmax, ymax = corners_xy.max(axis=0)
        return (xmin, xmax, ymin, ymax)
        #(xmin, ymin), (xmax, ymax) = P@np.diag(self.scale_xy).T + self.origin_xy
        #return (xmin, xmax, ymin, ymax)

    def _get_mpl_transform(self):
        from matplotlib.transforms import Affine2D
        a = Affine2D().translate(0.5, 0.5).scale(1, -1)
        mat1 = np.eye(3)
        mat1[:2, :2] = self.norm_trans_ij
        mat1[:2,  2] = 0.5, 0.5
        b = Affine2D(mat1).rotate_deg(90.0)
        mat2 = np.eye(3)
        mat2[:2, :2] = self.xy_trans_norm
        mat2[:2,  2] = self.origin_xy
        c = Affine2D(mat2)
        return a + b + c

    def imshow(self, *, ax=None, vmin=None, vmax=None, transform='auto',
               interpolation='none', origin='lower', **kw):
        from matplotlib.pyplot import gca
        ax = gca() if ax is None else ax
        if transform == 'auto':
            t = self._get_mpl_transform()
            transform = t + ax.transData
        from matplotlib.image import AxesImage
        im = AxesImage(ax,
                       transform=transform,
                       interpolation=interpolation,
                       origin=origin,
                       **kw)
        im.set_data(self)
        im.set_clip_path(ax.patch)
        im.set_extent(im.get_extent())
        im._scale_norm(None, vmin, vmax)
        ax.add_image(im)
        return im
        #ax.imshow(self,
        #          transform=transform,
        #          interpolation=interpolation,
        #          **kw)

    def __array_finalize__(self, obj):

        super().__array_finalize__(obj)

        if obj is None:
            return

        self.origin_xy = getattr(obj, 'origin_xy', None)
        self.rotmat_xy = getattr(obj, 'rotmat_xy', None)
        self.scale_xy  = getattr(obj, 'scale_xy', None)
        self.scale_ij  = getattr(obj, 'scale_ij', None)
        self.ttype     = getattr(obj, 'ttype', None)

        if self.scale_xy is None:
            return

        if self.scale_ij is None and self.ndim != 2:
            return

        self.recompute_transformations()

    def recompute_transformations(self):
        sx, sy = self.scale_xy
        h, w = self.scale_ij_or_shape

        self.origin_ij = np.r_[h, w]/2
        # Names are {to}_trans_{from}
        # An invertible 2x2 matrix M = [[a, b], [c, d]] has an inverse
        #  inv(M) = [[d, -b], [-c, a]] / det(M),
        # where
        #  det(M) = ad - bc.
        # Also
        #   inv(AB) = inv(B)inv(A).
        # This is how the inverse transformations are determined.

        self.xy_trans_norm = (np.array([[sx,     0.0],
                                        [    0.0, sy]]) @ self.rotmat_xy).astype(self.ttype)
        self.norm_trans_xy = (self.rotmat_xy.T @ np.array([[1.0/sx, 0.0],
                                                           [0.0, 1.0/sy]])).astype(self.ttype)

        self.ij_trans_norm = np.array([[0.0,  -h],
                                       [  w, 0.0]]).astype(self.ttype)
        self.norm_trans_ij = np.array([[0.0,  1.0/w],
                                       [-1.0/h, 0.0]]).astype(self.ttype)

        self.ij_trans_xy = self.ij_trans_norm @ self.norm_trans_xy
        self.xy_trans_ij = self.xy_trans_norm @ self.norm_trans_ij

    def ij(self, p_xy, *, dtype=None, clamp=False, floor=None):
        assert p_xy.shape[-1] == 2
        p_ij = (p_xy - self.origin_xy) @ self.ij_trans_xy.T + self.origin_ij
        if clamp:
            h, w = self.scale_ij_or_shape
            p_ij = p_ij.clip((0, 0), (h - 1, w - 1))
        floor = p_ij.dtype.kind in 'iu' if floor is None else floor
        if floor:
            np.floor(p_ij, out=p_ij)
        if dtype is not None:
            if p_ij.dtype.kind in 'iu' and not floor:
                warn('casting to integer dtype without floor=True implies '
                     'integer truncation, which is produces incorrect results '
                     '(e.g., the integer truncation of ±0.9 is 0, not ±1).')
            p_ij = p_ij.astype(dtype)
        return p_ij

    def ij_(self, p_xy, *, clamp=False, floor=False):
        assert p_xy.shape[-1] == 2
        p_xy -= self.origin_xy
        np.dot(p_xy, self.ij_trans_xy.T, out=p_xy)
        p_xy += self.origin_ij
        if clamp:
            h, w = self.scale_ij_or_shape
            p_xy.clip((0, 0), (h - 1, w - 1), out=p_xy)
        if p_xy.dtype.kind in 'iu':
            warn('in-place ij_() for integer dtype implies integer truncation,'
                 'which is produces incorrect results (e.g., the integer '
                 'truncation of ±0.9 is 0, not ±1).')
            warn('floor for integer dtypes does nothing by definition')
        if floor:
            np.floor(p_xy, out=p_xy)
        return p_xy

    def xy(self, p_ij, *, compensate_subpixel=None):
        assert p_ij.shape[-1] == 2
        if compensate_subpixel is None:
            if p_ij.dtype.kind not in 'iu':
                warn('refusing to compensate for subpixels in non-integer dtypes, '
                     'cast to integer dtype first or specify compensate_subpixel=False')
                compensate_subpixel = False
            else:
                compensate_subpixel = True
        if compensate_subpixel:
            p_ij = p_ij + 0.5
        #p_xy = (self.xy_trans_ij @ (p_ij + 0.5 - self.origin_ij).T).T + self.origin_xy
        p_xy = (p_ij - self.origin_ij) @ self.xy_trans_ij.T + self.origin_xy
        return p_xy

    def xy_(self, p_ij, *, compensate_subpixel=None):
        assert p_ij.shape[-1] == 2
        if compensate_subpixel is None:
            compensate_subpixel = False
            if p_ij.dtype.kind not in 'iu':
                warn('refusing to compensate for subpixels in non-integer dtypes, '
                     'cast to integer dtype first or specify compensate_subpixel=False')
        if compensate_subpixel:
            if p_ij.dtype.kind in 'iu':
                raise ValueError('cannot have compensate_subpixel=True with integer dtype')
            p_ij = p_ij + 0.5
        p_ij -= self.origin_ij
        np.dot(p_ij, self.xy_trans_ij.T, out=p_ij)
        p_ij += self.origin_xy
        return p_ij

    @property
    def dij(self):
        return self.ij_trans_xy

    @property
    def dxy(self):
        return self.xy_trans_ij

    @property
    def aspect_xy(self):
        return self.scale_xy[1] / self.scale_xy[0]

@(lambda f: f() or f)
def _selftest():
    lg = LocatedGrid([[0, 0], [0, 0]], scale_xy=np.r_[100, 100], origin_xy=np.r_[0.0, 0.0])
    assert np.allclose(lg.xy(np.r_[0, 0]), [-25, 25])
    #assert np.allclose(lg.xy(np.r_[0.5, 0.5]                           ), [-25, 25])
    assert np.allclose(lg.xy(np.r_[0.5, 0.5], compensate_subpixel=False), [-25, 25])
    assert np.allclose(lg.ij(np.r_[-25, 25]), [0.5, 0.5])
    assert np.allclose(lg.ij(np.r_[-25, 25], dtype=int), [0, 0])
