import torch
from ..types import Example


def rotate_image_coords(R, I, J):

    h, w = I.shape
    assert J.shape == I.shape

    # X, Y \in (-1.0, +1.0)
    #X =  (2/w*(J + 0.5) - 1)
    #Y = -(2/h*(I + 0.5) - 1)
    # X \in [-w/2 + 0.5, w/2 - 0.5]
    X =  ((J + 0.5) - w/2)
    Y = -((I + 0.5) - h/2)
    del I, J

    P = torch.stack([X, Y], axis=-1)
    del X, Y

    # Transpose R because R @ X.T = (X @ R.T).T
    P_ = P @ R.T
    X_, Y_ = torch.unbind(P_, axis=-1)
    del P, P_

    #J_ = w/2*( X_ + 1) % w
    #I_ = h/2*(-Y_ + 1) % h
    J_ = ( X_ + w/2) % w
    I_ = (-Y_ + h/2) % h
    del X_, Y_

    return I_, J_


def image_coords(im_shape, *, device=None, dtype=None):
    if hasattr(im_shape, 'shape'):
        device   = im_shape.device if device is None else device
        #dtype    = im_shape.device if dtype  is None else dtype
        im_shape = im_shape.shape
    kw = dict(device=device, dtype=dtype)
    rows, cols = im_shape[-2:]
    return (torch.arange(rows, **kw)[:, None].expand(-1, cols),
            torch.arange(cols, **kw)[None, :].expand(rows, -1))


def rotate_image(R, im):
    # We gather pixels /from/ the resulting pixel coordinates (I_, J_),
    # therefore we need to use the inverse rotation of R, which is R.T.
    I,  J  = image_coords(im, dtype=R.dtype)
    I_, J_ = rotate_image_coords(R.T, I, J)
    return im[I_.long(), J_.long()]


def rotate_vertices(R, vertices):
    if 0 == vertices.size:
        return vertices
    return vertices @ R.T


def sample_rotation_matrix(**kw):
    coin_prob = torch.tensor(0.5, **kw)
    perm_xy   = torch.bernoulli(coin_prob)
    reflect_x = torch.bernoulli(coin_prob)
    reflect_y = torch.bernoulli(coin_prob)

    R_perm = torch.eye(2, **kw)
    if perm_xy:
        R_perm = torch.roll(R_perm, 1, dims=0)

    R_sign = torch.eye(2, **kw)
    if reflect_x:
        R_sign[:, 0] *= -1
    if reflect_y:
        R_sign[:, 1] *= -1

    #theta = torch.empty_like(coin_prob).uniform_(-torch.pi, torch.pi)
    #R_theta = torch.tensor([[torch.cos(theta), -torch.sin(theta)],
    #                        [torch.sin(theta),  torch.cos(theta)]],
    #                       **kw)

    return R_perm @ R_sign


def jitter(example: Example[torch.Tensor], *, dtype) -> Example[torch.Tensor]:

    from config import mask_windows

    ctx = example.context.copy()
    tgt = example.target.copy()
    smp = example.sample.copy()

    image_tensors    = (ctx.image,    tgt.image,    smp.image)
    segments_tensors = (ctx.segments, tgt.segments, smp.segments)

    [device] = list({t.device for t in image_tensors + segments_tensors if t is not None})
    assert {torch.uint8} == (dtypes := {t.dtype for t in image_tensors if t is not None}), dtypes
    assert {dtype} == (dtypes := {t.dtype for t in segments_tensors if t is not None}), dtypes

    rotmat = sample_rotation_matrix().to(dtype=dtype, device=device)

    ctx.image = rotate_image(rotmat, ctx.image) if ctx.image is not None else None
    tgt.image = rotate_image(rotmat, tgt.image) if tgt.image is not None else None

    ctx.segments = rotate_vertices(rotmat, ctx.segments) if ctx.segments is not None else None
    tgt.segments = rotate_vertices(rotmat, tgt.segments) if tgt.segments is not None else None

    if mask_windows:
        from ..lisa.occupancy_grid import OccupancyGrid
        example.context.image &= ~OccupancyGrid.WINDOW_BIT
        example.target.image  &= ~OccupancyGrid.WINDOW_BIT

    return Example(context=ctx, target=tgt, sample=smp)
