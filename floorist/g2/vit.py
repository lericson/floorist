import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    r"""
    Implementation of patch embedding encoding layer.

    Args:
        image_size (int, int):
            Input image size.

        patch_size (int):
            Patch size, input image will be split into prod(image_size) // (patch_size**2) patches.

        in_channels (int):
            Input channel dimension (default = 3 for RGB).

        embed_dim (int):
            The embedding dimension.

    """
    def __init__(self,
                 image_size=(224, 224),
                 patch_size=16,
                 in_channels=3,
                 embed_dim=768):

        super().__init__()
        self.num_patches = (image_size[0] // patch_size) * (image_size[1] // patch_size)
        self.proj = nn.Conv2d(in_channels, embed_dim, patch_size, patch_size)

    def forward(self, x):
        # x.shape = B, C, H, W
        x = self.proj(x)
        # x.shape = B, E, h, w
        x = x.flatten(2)
        # x.shape = B, E, hw
        x = x.transpose(1, 2)
        # x.shape = B, hw, E
        return x


class PatchDebedding(nn.Module):
    def __init__(self, image_size=(224, 224), patch_size=16, out_channels=3, embed_dim=768):
        super().__init__()
        self.patched_size = (image_size[0] // patch_size), (image_size[1] // patch_size)
        self.embed_dim = embed_dim
        self.deproj = nn.ConvTranspose2d(embed_dim, out_channels, patch_size, patch_size)

    def forward(self, x):
        # x.shape = B, hw, E
        x = x.transpose(1, 2)
        # x.shape = B, E, hw
        x = x.unflatten(dim=2, sizes=self.patched_size)
        # x.shape = B, E, h, w
        x = self.deproj(x)
        # x.shape = B, C, H, W
        return x


class PositionalEmbedding(nn.Module):
    r"""
    Adds learnable positional embeddings to the inputs.

    """
    def __init__(self, seq_len, embed_dim):
        super().__init__()
        self.embedding = nn.Parameter(torch.zeros(1, seq_len, embed_dim))

    def forward(self, x):
        return x + self.embedding


def MLPBlock(input_dim, hidden_dim, dropout_rate=0.1):
    r"""
    Implementation of the MLP / feed-forward block.

    Args:
        input_dim (int):
            Input dimension, same as the output dimension.

        hidden_dim (int):
            Dimension of the hidden fully-connected layer.

        dropout_rate (float):
            Probability of an element to be zeroed. Default: 0.5.

    """

    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout_rate),
        nn.Linear(hidden_dim, input_dim),
        nn.Dropout(dropout_rate)
    )


class Attention(nn.Module):
    r"""
    Implementation of multi-head self-attention block.
    See `Attention Is All You Need <https://arxiv.org/abs/1706.03762>`

    Args:
        embed_dim (int):
            Embedding dimension.

        num_heads (int):
            Number of attention heads.

        atten_drop (float):
            Dropout rate of the attentive vector.

        proj_drop (float):
            Dropout rate of the output projection.

    """
    def __init__(self,
                 embed_dim,
                 num_heads,
                 atten_drop=0.0,
                 proj_drop=0.0):

        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.scale = (embed_dim // num_heads) ** -0.5
        self.qkv_proj = nn.Linear(embed_dim, embed_dim * 3)
        self.out_proj = nn.Linear(embed_dim, embed_dim * 1)
        self.atten_drop = nn.Dropout(atten_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        b, l, c = x.size()
        assert c == self.embed_dim

        qkv = self.qkv_proj(x)
        qkv = qkv.reshape(b, l, 3, self.num_heads, c // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)

        q, k, v = qkv[0, ...], qkv[1, ...], qkv[2, ...]

        a = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        a = a.softmax(dim=-1)
        a = self.atten_drop(a)

        x = torch.matmul(a, v).transpose(1, 2).reshape(b, l, c)
        x = self.proj_drop(self.out_proj(x))

        return x


class Residual(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, x):
        return x + self.module(x)


class ResidualReZero(nn.Module):
    def __init__(self, module, dtype=None, device=None, **kw):
        super().__init__()
        self.module = module
        self.alpha = nn.Parameter(torch.zeros((1,), dtype=dtype, device=device))

    def forward(self, x):
        return x + self.alpha*self.module(x)


def EncoderBlock(embed_dim,
                 num_heads,
                 hidden_dim,
                 atten_drop=0.,
                 proj_drop=0.,
                 re_zero=False):
    r"""
    Implementation of the transformer encoder block.

    Args:
        embed_dim (int):
            Embedding dimension.

        num_heads (int):
            Number of attention heads.

        hidden_dim (int):
            Hidden dimension in `MLPBlock` module.

        atten_drop (float):
            Dropout rate of attentive vector in `Attention` module.

        proj_drop (float):
            Dropout rate of output projection in `Attention` module.

        mlp_drop (float):
            Dropout rate in `MLPBlock` module.

        re_zero (bool):
            Use ReZero.

    """

    residual_cls = ResidualReZero if re_zero else Residual

    attn = Attention(embed_dim, num_heads, atten_drop, proj_drop)
    mlp  = MLPBlock(embed_dim, hidden_dim, proj_drop)

    # NOTE ReZero people say you shouldn't use LayerNorm also.
    return nn.Sequential(
        residual_cls(nn.Sequential(nn.LayerNorm(embed_dim), attn)),
        residual_cls(nn.Sequential(nn.LayerNorm(embed_dim), mlp)),
    )


def Transformer(num_layers,
                embed_dim,
                num_heads,
                hidden_dim,
                seq_length,
                atten_drop=0.,
                proj_drop=0.,
                re_zero=False):
    r"""
    Implementation of transformer encoder for feature extraction. This has been
    amended with ReZero, of course.

    See `An Image is Worth 16x16 Words: Transformers for Image Recognition at
    Scale <https://arxiv.org/abs/2010.11929>.`

    """

    encoders = [EncoderBlock(embed_dim, num_heads, hidden_dim, atten_drop,
                             proj_drop, re_zero)
                for _ in range(num_layers)]

    return nn.Sequential(
        PositionalEmbedding(seq_length, embed_dim),
        nn.Dropout(proj_drop),
        nn.Sequential(*encoders),
        nn.LayerNorm(embed_dim))


class ViT(nn.Module):
    def __init__(self,
                 image_size=(384, 384),
                 patch_size=16,
                 in_channels=3,
                 num_classes=1000,
                 embed_dim=768,
                 num_layers=12,
                 num_heads=12,
                 hidden_dim=3072,
                 atten_drop=0.,
                 proj_drop=0.1,
                 repr_dim=None,
                 re_zero=False,
                 classifier='token'):

        super().__init__()

        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.repr_dim = repr_dim

        # sub modules
        self.patch_embedding = PatchEmbedding(image_size, patch_size, in_channels, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.classifier = classifier

        seq_length = 1 + self.patch_embedding.num_patches

        self.encoder = Transformer(num_layers,
                                   embed_dim,
                                   num_heads,
                                   hidden_dim,
                                   seq_length,
                                   atten_drop,
                                   proj_drop,
                                   re_zero)

        if repr_dim is not None:
            self.head = nn.Sequential(
                nn.Linear(embed_dim, repr_dim),
                nn.Tanh(),
                nn.Linear(repr_dim, num_classes)
            )
        else:
            self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.patch_embedding(x)
        *b, n, e = x.size()
        x = torch.cat([self.cls_token.expand(*b, 1, e), x], dim=1)

        x = self.encoder(x)

        if self.classifier == 'token':
            x = x[..., 0, :]
        elif self.classifier == 'gap':
            x = x.mean(axis=-2)
        else:
            raise ValueError(self.classifier)

        return self.head(x)


def build_head(repr_dim, num_classes):
    num_classes = 1 if num_classes == 2 else num_classes
    return nn.Linear(repr_dim, num_classes)


if __name__ == "__main__":
    mod = ViT(classifier='gap')
    im = torch.empty((1, 3, 384, 384)).normal_()
    out = mod(im)
