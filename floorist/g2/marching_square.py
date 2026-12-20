import torch
from itertools import product


def _lut(dims=2) -> torch.Tensor:
    """Generate a lookup table of line segments that can be used in the Marching
    Squares algorithm.

    The lookup table is represented as a tensor of shape (max_corner_sum, 1, 2,
    dims), where max_corner_sum dimension maps the corner sums to line segments
    (1 segment), and each line segment is represented as a pair of
    dims-dimensional coordinates.
    """

    pos = list(product((0, 1), repeat=dims))
    weights = [2**i for i in range(2**dims)]

    verts = range(2**dims)
    edges = {(u, v) for u in verts for v in verts if u < v}
    edges_sum: list[None | tuple[int, int]]
    edges_sum = [None]*(2*max(weights))

    tuplets  = {(u, v) for u, v in edges
                if sum(abs(pos[u][d] - pos[v][d]) for d in range(dims)) == 1}

    for u, v in tuplets:
        s = weights[u] + weights[v]
        assert edges_sum[s] is None, (s, (u, v), edges_sum[s])
        edges_sum[s] = (u, v)

    triplet_edges  = {(u, v) for u, v in edges
                      if sum(abs(pos[u][d] - pos[v][d]) for d in range(dims)) == 1}
    triplet_edges |= {(v, u) for u, v in triplet_edges}
    triplets = {(u, v, w)
                for u, v in triplet_edges
                for v_, w in triplet_edges
                if v == v_ and u < w}

    for u, v, w in triplets:
        s = weights[u] + weights[v] + weights[w]
        assert edges_sum[s] is None, (s, (u, v, w), edges_sum[s])
        #edges_sum[s] = ((u, v), (v, w))
        edges_sum[s] = (u, w)

    def seg(u, v): return (pos[u], pos[v])
    segs = [seg(*uv) if uv else seg(0, 0) for uv in edges_sum]

    assert len(segs) == 4**dims, len(segs)

    return torch.ByteTensor(segs)[:, None, :, :]


corner_segments = _lut()
vertices = None
edge_count_kernel = None


def march(image: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Marching Squares algorithm on a binary image represented as a 2D tensor
    of shape (height, width).

    This algorithm finds the contours of the binary image and returns them as a
    tensor of shape (num_segments, 2, 2), where num_segments is the number of
    line segments in the contours and each line segment is represented as a
    pair of 2D coordinates.

    The algorithm works by dividing the image into a grid of cells and
    identifying the contours within each cell using the lookup table generated
    by _lut. The resulting line segments are then transformed to their
    corresponding 2D coordinates in the original image.
    """

    h, w = image.shape[-2:]

    global corner_segments
    global edge_count_kernel
    global vertices

    if vertices is None or vertices[0].shape != w-1 or vertices[1].shape != h-1:
        # Mapping of i,j to x,y
        vert_y = torch.linspace(+1, -1, 2*h + 1)[1::2, None].expand(-1, w)
        vert_x = torch.linspace(-1, +1, 2*w + 1)[None, 1::2].expand(h, -1)
        vertices = (vert_y, vert_x)

    if edge_count_kernel is None:
        edge_count_kernel = (1 << torch.arange(4)).view(2, 2).T

    corner_segments   = corner_segments.to(image)
    edge_count_kernel = edge_count_kernel.to(image)
    (vert_y, vert_x)  = vertices
    vert_y            = vert_y.to(image)
    vert_x            = vert_x.to(image)
    vertices          = (vert_y, vert_x)

    corner_index = torch.conv2d(image[..., None, :, :], edge_count_kernel[None, None])
    corner_index = corner_index[..., 0, :, :]

    if mask is not None:
        assert mask.shape == image.shape
        for si, sj in product((0, 1), repeat=2):
            mask_window = mask[..., si:h-1+si, sj:w-1+sj]
            corner_index[mask_window] = 0

    # conv2d is not exact on all backends, so round before indexing.
    segments = corner_segments[corner_index.round().long()].float()

    non_null_segments = torch.any(segments[..., 0, :] != segments[..., 1, :], dim=-1)

    segments[..., 0] *=  2/w
    segments[..., 0] += vert_x[:-1, :-1, None, None]
    segments[..., 1] *= -2/h
    segments[..., 1] += vert_y[:-1, :-1, None, None]

    return segments, non_null_segments


def non_null_to_slices(segments: torch.Tensor, non_null: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    lens = torch.count_nonzero(non_null, dim=(1, 2, 3))
    ends = lens.cumsum(dim=0)
    starts = ends - lens
    stack = segments[non_null]
    return stack, torch.stack((starts, ends), dim=-1)


def march_stack(image: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    return non_null_to_slices(*march(image, mask=mask))


if __name__ == "__main__":

    image = torch.as_tensor([[[1, 1, 1, 1, 1, 1],
                              [1, 0, 0, 0, 0, 1],
                              [1, 0, 0, 0, 0, 1],
                              [1, 0, 0, 0, 0, 1],
                              [1, 0, 0, 0, 0, 1],
                              [1, 1, 1, 1, 1, 1]],

                             [[0, 0, 0, 0, 0, 0],
                              [0, 0, 0, 0, 0, 0],
                              [0, 0, 0, 0, 0, 0],
                              [0, 0, 0, 0, 0, 0],
                              [0, 0, 0, 0, 0, 0],
                              [0, 0, 0, 0, 0, 0]],

                             [[0, 0, 0, 0, 0, 0],
                              [0, 0, 0, 0, 0, 0],
                              [0, 0, 1, 0, 0, 0],
                              [0, 0, 1, 0, 0, 0],
                              [0, 0, 0, 0, 0, 0],
                              [0, 0, 0, 0, 0, 0]]],
                              dtype=torch.uint8)

    from ..utils import print_arr
    segments, non_null_mask = march(image)
    print_arr('image', image)
    print_arr('segments', segments)
    print_arr('non_null_mask', non_null_mask)

    segments_stack, slices = non_null_to_slices(segments, non_null_mask)
    print_arr('slices', slices)
    print_arr('segments_stack', segments_stack)
