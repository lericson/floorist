from warnings import warn

import numpy as np
import torch
from torch import nn
from torch.nn import init
from torch.nn.parameter import Parameter


#weight_init_ = init.normal_
weight_init_ = init.xavier_uniform_


def flatinds(arr, shape):
    "Flatten vertex indices"
    assert arr.shape[-1] == len(shape)
    out = torch.zeros_like(arr[..., 0])
    fac = 1
    for dim in range(len(shape))[::-1]:
        out += fac*arr[..., dim]
        fac *= shape[dim]
    return out


assert (inds := flatinds(torch.tensor([[3, 5], [3, 0]]), (10, 10)).tolist()) == [35, 30], inds
assert (inds := flatinds(torch.tensor([[[3, 5], [3, 0]]]), (10, 10)).tolist()) == [[35, 30]], inds


class ImageEmbedding(nn.Module):
    "Image embedding for grid maps"

    def __init__(self, im_shape, pixel_vocab, embed_dim, max_num_pixels,
                 device=None, dtype=None):
        kw = {'device': device, 'dtype': dtype}
        super(ImageEmbedding, self).__init__()

        pixel_vocab = torch.as_tensor(pixel_vocab, **kw)
        pixel_vocab, pixel_vocab_index = torch.unique(pixel_vocab, return_inverse=True)
        int_max = torch.iinfo(pixel_vocab_index.dtype).max
        pixel_vocab_embed_row = nongrad_param(torch.full(torch.Size([pixel_vocab.max()+1]), int_max, **kw))
        pixel_vocab_embed_row[pixel_vocab] = pixel_vocab_index

        self.coord_embed_weight = Parameter(torch.empty((*im_shape, embed_dim), **kw))
        self.pixel_embed_weight = Parameter(torch.empty((len(pixel_vocab), embed_dim), **kw))
        self.null_pixel_embed = Parameter(torch.empty((1, embed_dim), **kw))

        self.embed_dim = embed_dim
        self.im_shape = im_shape
        self.pixel_vocab = pixel_vocab
        self.pixel_embed_row = pixel_vocab_embed_row
        self.max_num_pixels = max_num_pixels
        self.shape = torch.Size((max_num_pixels, embed_dim))
        self.reset_parameters()

    def reset_parameters(self):
        weight_init_(self.coord_embed_weight)
        weight_init_(self.pixel_embed_weight)
        weight_init_(self.null_pixel_embed)

    def forward(self, im):
        im = im.squeeze()
        im = self.pixel_embed_row[im.long()]

        assert im.shape == self.im_shape

        coord_embed = self.coord_embed_weight[im != 0]

        im_nonzero = im[im != 0]

        pixels_embed = self.pixel_embed_weight[im_nonzero.long()]

        num_nonzero = im_nonzero.shape[0]
        if self.max_num_pixels < num_nonzero:
            warn('more non-zero pixels than maximum number of pixels')
            num_nonzero = self.max_num_pixels

        im_embed = torch.tile(self.null_pixel_embed, (self.max_num_pixels, 1))
        im_embed[:num_nonzero]  = pixels_embed[:num_nonzero]
        im_embed[:num_nonzero] += coord_embed[:num_nonzero]

        return im_embed

TOK_STOP = 0
TOK_START = 1
NUM_CODE_TOKENS = 2

NUM_COORDS_PER_VERTEX    = 2
NUM_VERTICES_PER_SEGMENT = 2

# Vertex Sequence Codec
#   - Knows codes
#   - Knows vertex grid
#   - Knows token vocabulary size
# Sequence Embedding
#   - Knows token embedding weights


def nongrad_param(tensor):
    return Parameter(tensor, requires_grad=False)


class VertexSequenceEncoder(nn.Module):
    def __init__(self, scale, vertex_grid_size, *, canonical_endpoints=False):
        super().__init__()
        self.scale = scale
        self.vertex_grid_size = nongrad_param(torch.as_tensor(vertex_grid_size))
        self.canonical_endpoints = canonical_endpoints
        assert NUM_COORDS_PER_VERTEX == len(vertex_grid_size)

    def quantize(self, segments):
        assert segments.dtype.is_floating_point
        # segments coordinates are in [-scale/2, +scale/2]
        segments  = segments.clone()
        segments += self.scale/2.0
        segments *= (self.vertex_grid_size) / self.scale
        return segments.long()

    def forward(self, segments):

        if segments.dtype.is_floating_point:
            segments = self.quantize(segments.detach())

        num_segs, num_verts_seg, num_coords_vert = segments.shape
        assert num_verts_seg == NUM_VERTICES_PER_SEGMENT
        assert num_coords_vert == NUM_COORDS_PER_VERTEX

        if self.canonical_endpoints:
            # Squared distance from the grid center, exact in integers.
            r2 = ((2*segments - (self.vertex_grid_size - 1))**2).sum(dim=-1)

        # Lose a dimension
        segments = flatinds(segments, self.vertex_grid_size)

        if self.canonical_endpoints:
            # Nearer endpoint first, ties by vertex index, so the sequence is a
            # function of the set of segments.
            swap = (r2[:, 1] < r2[:, 0]) | ((r2[:, 1] == r2[:, 0]) & (segments[:, 1] < segments[:, 0]))
            segments = torch.where(swap[:, None], segments.flip(-1), segments)

        # Remove zero length segments
        #segments = segments[segments[..., 0] != segments[..., 1]]

        # Flip so first endpoint is lower one.
        #flip = segments[..., 1] < segments[..., 0]
        #tmp = segments.clone()
        #segments[flip, 0] = tmp[flip, 1]
        #segments[flip, 1] = tmp[flip, 0]

        #segments = torch.unique(segments, dim=0)

        tokens       = torch.empty(2 + len(segments)*num_verts_seg,
                                   device=segments.device,
                                   dtype=segments.dtype)
        tokens[0]    = TOK_START
        tokens[1:-1] = segments.reshape(-1) + NUM_CODE_TOKENS
        tokens[-1]   = TOK_STOP

        return tokens

    def sequences(self, segments_list):
        "Same as [self(segs) for segs in segments_list], quantizing all at once"
        counts = [len(segs) for segs in segments_list]
        tokens = self(torch.cat(list(segments_list)))[1:-1]
        start  = tokens.new_tensor([TOK_START])
        stop   = tokens.new_tensor([TOK_STOP])
        return [torch.cat((start, part, stop))
                for part in tokens.split([NUM_VERTICES_PER_SEGMENT*n for n in counts])]


class VertexSequenceDecoder(nn.Module):
    def __init__(self, scale, vertex_grid_size):
        super().__init__()
        self.scale = scale
        self.vertex_grid_size = nongrad_param(torch.as_tensor(vertex_grid_size))
        assert NUM_COORDS_PER_VERTEX == len(vertex_grid_size)
        self.num_vertex_tokens = nongrad_param(torch.prod(self.vertex_grid_size))
        self.vertex_grid_inds = nongrad_param(torch.stack(torch.meshgrid(*map(torch.arange, vertex_grid_size), indexing='ij'), dim=-1))
        self.vertex_grid_inds_flat = nongrad_param(self.vertex_grid_inds.reshape(self.num_vertex_tokens, NUM_COORDS_PER_VERTEX))
        self.vocab_size = NUM_CODE_TOKENS + self.num_vertex_tokens

    def dequantize(self, segments):
        assert not segments.dtype.is_floating_point
        segments  = segments.clone()
        segments  = segments.float() + 0.5
        segments *= self.scale / self.vertex_grid_size
        segments -= self.scale / 2.0
        return segments

    def forward(self, tokens, *, dequantize=True):

        if tokens[0] == TOK_START:
            tokens = tokens[1:]

        stop_idx = torch.argwhere(tokens == TOK_STOP)
        if 0 < len(stop_idx):
            tokens = tokens[:stop_idx[0]]

        verts = tokens - NUM_CODE_TOKENS

        assert torch.all(0 <= verts)
        assert torch.all(verts < self.num_vertex_tokens)

        verts = self.vertex_grid_inds_flat[verts]

        num_segs = len(verts) // NUM_VERTICES_PER_SEGMENT
        if len(verts) != num_segs * NUM_VERTICES_PER_SEGMENT:
            warn('num vertices not divisible by verts per segment, cutting')
            verts = verts[:num_segs * NUM_VERTICES_PER_SEGMENT]

        segments = verts.reshape(num_segs, NUM_VERTICES_PER_SEGMENT, verts.shape[-1])

        if dequantize:
            segments = self.dequantize(segments)

        return segments


class StructuredVertexTable(nn.Module):
    """Embeddings of the vertices of a grid, as the sum of learned embeddings
    of (a subset of) the vertex's row, column, distance from the grid center
    (in quarter cells) and position within the dicing grid, plus an optional
    per-vertex residual that starts at zero. Each of the n parts is
    initialized with std/sqrt(n), so their sum has std *std*."""

    def __init__(self, vertex_grid_size, dicing_factor, embed_dim, *, std, residual=True,
                 features=('row', 'col', 'radius', 'dice')):
        super().__init__()
        h, w = map(int, vertex_grid_size)
        i, j = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
        i, j = i.reshape(-1), j.reshape(-1)
        radius = torch.round(4*torch.hypot(i - (h - 1)/2, j - (w - 1)/2)).long()
        phase  = (i % dicing_factor)*dicing_factor + (j % dicing_factor)
        parts = {'row': (i, h), 'col': (j, w), 'radius': (radius, int(radius.max()) + 1),
                 'dice': (phase, dicing_factor**2)}
        parts = [parts[name] for name in features]
        parts_idx = torch.stack([idx for idx, _ in parts], dim=-1)
        self.register_buffer('parts_idx', parts_idx, persistent=False)
        self.parts = nn.ParameterList([Parameter(torch.empty((n, embed_dim))) for _, n in parts])
        for part in self.parts:
            init.normal_(part, std=std/np.sqrt(len(parts)))
        self.residual = Parameter(torch.zeros((h*w, embed_dim))) if residual else None
        self.num_vertices = h*w

    def forward(self, verts=None):
        "Rows for vertex indices *verts*, or the whole table"
        idx = self.parts_idx if verts is None else self.parts_idx[verts]
        rows = sum(part[idx[..., k]] for k, part in enumerate(self.parts))
        if self.residual is not None:
            rows = rows + (self.residual if verts is None else self.residual[verts])
        return rows


class FourierVertexTable(nn.Module):
    """Embeddings of the vertices of a grid, as a learned linear map of fixed
    Fourier features plus an optional per-vertex residual that starts at zero.
    The features are sines and cosines of the row, column and distance from the
    grid center at *num_freqs* geometrically spaced periods, from the grid size
    down to two cells, and of the position within the dicing grid."""

    def __init__(self, vertex_grid_size, dicing_factor, embed_dim, *, std, num_freqs=32, residual=True,
                 features=('row', 'col', 'radius', 'dice')):
        super().__init__()
        h, w = map(int, vertex_grid_size)
        i, j = torch.meshgrid(torch.arange(h, dtype=torch.float64),
                              torch.arange(w, dtype=torch.float64), indexing='ij')
        i, j = i.reshape(-1), j.reshape(-1)
        radius  = torch.hypot(i - (h - 1)/2, j - (w - 1)/2)
        periods = torch.logspace(np.log10(max(h, w)), np.log10(2.0), num_freqs, dtype=torch.float64)
        coords  = {'row': i, 'col': j, 'radius': radius}
        phases  = [2*torch.pi*coords[name][:, None]/periods for name in features if name in coords]
        if 'dice' in features:
            phases += [2*torch.pi*(coord % dicing_factor)[:, None]/dicing_factor for coord in (i, j)]
        phases  = torch.concat(phases, dim=-1)
        features = torch.concat((torch.sin(phases), torch.cos(phases)), dim=-1)
        self.register_buffer('features', features.float(), persistent=False)
        self.linear = nn.Linear(features.shape[-1], embed_dim, bias=False)
        # Features have mean square 1/2, so this gives rows of std *std*.
        init.normal_(self.linear.weight, std=std*np.sqrt(2/features.shape[-1]))
        self.residual = Parameter(torch.zeros((h*w, embed_dim))) if residual else None
        self.num_vertices = h*w

    def forward(self, verts=None):
        "Rows for vertex indices *verts*, or the whole table"
        feats = self.features if verts is None else self.features[verts]
        rows = self.linear(feats)
        if self.residual is not None:
            rows = rows + (self.residual if verts is None else self.residual[verts])
        return rows


class SequenceEmbedding(nn.Module):
    def __init__(self, vocab_size, max_num_segments, embed_dim, *, vertex_table=None):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_num_segments = max_num_segments
        self.max_num_tokens = 2 + max_num_segments*NUM_VERTICES_PER_SEGMENT
        def embed_param(*shape):
            return Parameter(torch.empty((*shape, embed_dim)))
        # Vertex tokens come from vertex_table if given, else from a table row each.
        self.vertex_table = vertex_table
        if vertex_table is None:
            self.token_embed_weight  = embed_param(self.vocab_size)
        else:
            self.code_embed_weight   = embed_param(NUM_CODE_TOKENS)
        #self.position_embed          = embed_param(self.max_num_tokens)
        self.vert_coord_embed_weight = embed_param(NUM_VERTICES_PER_SEGMENT)
        self.seg_num_embed_weight    = embed_param(self.max_num_segments)
        self.reset_parameters()

    def reset_parameters(self):
        if self.vertex_table is None:
            weight_init_(self.token_embed_weight)
        else:
            weight_init_(self.code_embed_weight)
        #weight_init_(self.position_embed)
        weight_init_(self.vert_coord_embed_weight)
        weight_init_(self.seg_num_embed_weight)

    def token_embed(self, tokens):
        if self.vertex_table is None:
            return self.token_embed_weight[tokens]
        is_code = tokens < NUM_CODE_TOKENS
        code = self.code_embed_weight[tokens.clamp(max=NUM_CODE_TOKENS - 1)]
        vert = self.vertex_table((tokens - NUM_CODE_TOKENS).clamp(min=0))
        return torch.where(is_code[..., None], code, vert)

    def forward(self, tokens):

        stop_idx = torch.argwhere(tokens == TOK_STOP)
        if 0 < len(stop_idx):
            tokens = tokens[:stop_idx[0]]

        num_tokens = tokens.shape[-1]
        if self.max_num_tokens < num_tokens:
            raise ValueError('max_num_tokens < num_tokens')

        token_embed = self.token_embed(tokens.detach())

        seq_embed = torch.zeros((self.max_num_tokens, self.embed_dim),
                                device=token_embed.device,
                                dtype=token_embed.dtype)
        #seq_embed = self.position_embed.clone()
        seq_embed[:num_tokens] += token_embed

        # Add per-vertex coordinate embedding. Important! Token sequence can
        # end in a partial segment, therefore round up so that we embed
        # coordinates for the half-built segment. Later on we erase the
        # embedding data beyond num_tokens.
        num_segs = min((num_tokens - 1) // NUM_VERTICES_PER_SEGMENT + 1, self.max_num_segments)
        num_verts = num_segs * NUM_VERTICES_PER_SEGMENT
        assert tokens[0] == TOK_START
        assert torch.all(NUM_CODE_TOKENS <= tokens[1:][:num_verts])

        vert_embed  = seq_embed[1:][:num_verts]
        vert_embed  = vert_embed.reshape(num_segs, NUM_VERTICES_PER_SEGMENT, self.embed_dim)

        vert_embed += self.vert_coord_embed_weight[None]
        vert_embed += self.seg_num_embed_weight[:num_segs, None]

        #assert torch.all(seq_embed[1:][:num_verts] == vert_embed.reshape(-1, self.embed_dim))
        #breakpoint()

        seq_embed[num_tokens:] = 0.0

        return seq_embed

    def forward_batch(self, seqs):
        """Same as torch.stack([self(seq) for seq in seqs]), in one pass.
        *seqs* is a list of 1-D token tensors, or a 2-D tensor."""

        T = self.max_num_tokens

        if isinstance(seqs, torch.Tensor):
            tokens = seqs
        else:
            tokens = nn.utils.rnn.pad_sequence(list(seqs), batch_first=True,
                                               padding_value=TOK_STOP)

        # Length up to the first stop token.
        is_stop = tokens == TOK_STOP
        lens = torch.where(is_stop.any(dim=-1),
                           is_stop.int().argmax(dim=-1),
                           tokens.shape[-1])
        if T < lens.max():
            raise ValueError('max_num_tokens < num_tokens')

        if tokens.shape[-1] < T:
            tokens = nn.functional.pad(tokens, (0, T - tokens.shape[-1]), value=TOK_STOP)
        tokens = tokens[..., :T].detach()

        pos   = torch.arange(T, device=tokens.device)
        valid = pos < lens[:, None]

        # Position p >= 1 is vertex (p - 1) % 2 of segment (p - 1) // 2.
        vert_idx = (pos - 1).clamp(min=0) % NUM_VERTICES_PER_SEGMENT
        seg_idx  = (pos - 1).clamp(min=0) // NUM_VERTICES_PER_SEGMENT
        is_vert  = valid & (1 <= pos) & (seg_idx < self.max_num_segments)
        seg_idx  = seg_idx.clamp(max=self.max_num_segments - 1)

        assert torch.all(tokens[:, 0] == TOK_START)
        assert torch.all(NUM_CODE_TOKENS <= tokens[is_vert])

        # Add in the same order as forward() so results are bit-identical.
        seq_embed = self.token_embed(tokens)
        seq_embed = torch.where(is_vert[..., None], seq_embed + self.vert_coord_embed_weight[vert_idx], seq_embed)
        seq_embed = torch.where(is_vert[..., None], seq_embed + self.seg_num_embed_weight[seg_idx], seq_embed)
        seq_embed = torch.where(valid[..., None], seq_embed, 0.0)

        return seq_embed


class SegmentsEmbedding(nn.Module):
    def __init__(self, scale, vertex_grid_size, max_num_segments, embed_dim, *,
                 vertex_table=None, canonical_endpoints=False):

        super().__init__()

        self.sequence          = VertexSequenceEncoder(scale, vertex_grid_size,
                                                       canonical_endpoints=canonical_endpoints)
        self.quantize          = self.sequence.quantize
        self.vertex_grid_size  = self.sequence.vertex_grid_size

        self.decode            = VertexSequenceDecoder(scale, vertex_grid_size)
        self.dequantize        = self.decode.dequantize
        self.num_vertex_tokens = self.decode.num_vertex_tokens
        self.vocab_size        = self.decode.vocab_size

        self.embed             = SequenceEmbedding(self.vocab_size, max_num_segments, embed_dim,
                                                   vertex_table=vertex_table)
        self.forward           = self.embed.forward
        self.forward_batch     = self.embed.forward_batch
        self.sequences         = self.sequence.sequences
        self.embed_dim         = self.embed.embed_dim
        self.max_num_tokens    = self.embed.max_num_tokens

        self.scale             = scale
        self.max_num_segments  = max_num_segments


@(lambda f: f())
def _selftest():
    import numpy as np
    print = lambda *a: None
    E = 16
    N = 100
    S = 2.0
    V = 4
    emb = SegmentsEmbedding(torch.tensor([S, S]), (V, V), N, E)
    qe = np.array([[0, 0], [1, 1], [2, 2], [3, 3]])
    ke = np.array([[-3*S/8, -3*S/8],
                   [-1*S/8, -1*S/8],
                   [ 1*S/8,  1*S/8],
                   [ 3*S/8,  3*S/8]])
    #S = S + S/V
    #ke = [[-S/2*(V - 1)/V, -S/2*(V - 1)/V],
    #      [ S/2*(V - 1)/V,  S/2*(V - 1)/V]]
    #      fro
    print()
    print(qe)
    print(ke)
    assert np.allclose((ko := emb.dequantize(torch.tensor(qe))), ke), (ko, ke)
    assert (qo := emb.quantize(torch.tensor(ke))).tolist() == qe.tolist(), (qo.tolist(), qe.tolist())

    print()
    qe = np.array([[0, 1], [3, 2]])
    ke = np.array([[-2.8*S/6, -0.8*S/6],
                   [ 2.8*S/6,  0.8*S/6]])
    print(ke)
    assert (qo := emb.quantize(torch.tensor(ke))).tolist() == qe.tolist(), (qo.tolist(), qe.tolist())

    S = 2.0
    V = 200
    emb = SegmentsEmbedding(torch.tensor([S+S/V, S+S/V]), (V, V), N, E)
    x = 1.0
    z = torch.tensor([[[-x, -x], [x, x]]])
    assert (qo := emb.quantize(z)).tolist() == (qe := [[[0, 0], [199, 199]]]), (qo.tolist(), qe)
    assert (so := emb.sequence(qo)).tolist() == (se := [1, 2, 200*199 + 199 + 2, 0]), (so.tolist(), se)
    assert (do := emb.decode(so, dequantize=False)).tolist() == (de := qo.tolist()), (do.tolist(), de)
    ko = emb.dequantize(do)
    print(do)
    print(ko)
    assert (qo := emb.quantize(ko)).tolist() == (qe := [[[0, 0], [199, 199]]]), (qo.tolist(), qe)
    assert torch.all((ko := emb.dequantize(qo)) - (ke := z) < 1e-3), (ko.tolist(), ke.tolist())
    def vertpairs(seq):
        return [{tuple(v0), tuple(v1)} for v0, v1 in seq.tolist()]
    x = 1.0
    z = torch.tensor([[[0.0, 0.0], [x, x]],
                      [[x/2, x/2], [0.0, 0.0]],
                      [[-x/2, -x/2], [x/2, x/2]],
                      [[x, x], [0.0, 0.0]]])
    qe = [{(100, 100), (199, 199)},
          {(149, 149), (100, 100)},
          {( 50,  50), (149, 149)},
          {(199, 199), (100, 100)}]
    se = [1,
          V*100+100+2, V*199+199+2,
          V*149+149+2, V*100+100+2,
          V* 50+ 50+2, V*149+149+2,
          V*199+199+2, V*100+100+2,
          0]
    assert vertpairs(qo := emb.quantize(z)) == qe, f'mismatch.\nobserved: {vertpairs(qo)}\nexpected: {qe}'
    assert (so := emb.sequence(qo)).tolist() == se, f'mismatch.\nobserved: {so.tolist()}\nexpected: {se}'
    assert vertpairs(do := emb.decode(so, dequantize=False)) == (de := vertpairs(qo)), (do.tolist(), de)
    assert (diffmax := torch.amax(diff := torch.abs((ko := emb.dequantize(do)) - (ke := z)))) < 0.01, (ko, ke, diff, diffmax)
del _selftest
