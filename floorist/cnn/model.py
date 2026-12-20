from math import isqrt
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models._api import get_model, register_model  # type: ignore[import-untyped]

from ..config import CNNConfig
from ..g2 import model, vit
from ..types import Batch, Loss


class CNN(nn.Module):
    def __init__(self, decoder, nbits) -> None:
        super().__init__()
        self.bit_chroma = model.BitChromatization(nbits=nbits)
        self.decoder = decoder

    def encode_contexts(self, contexts: torch.Tensor | Batch.Modalities) -> torch.Tensor:
        if isinstance(contexts, torch.Tensor):
            return contexts
        assert contexts.image is not None
        return self.bit_chroma(torch.stack(contexts.image))

    def autoencode(self, contexts: Batch.Modalities[torch.Tensor]) -> torch.Tensor:
        ctx_emb = self.encode_contexts(contexts)
        return self.decoder(ctx_emb)

    def loss(self, batch: Batch[torch.Tensor]) -> Loss:
        outputs = self.autoencode(batch.contexts)
        target_images = torch.stack(batch.targets.image)[..., None, :, :].float()
        nll = F.binary_cross_entropy_with_logits(outputs, target_images)
        mle = 0.5 < torch.sigmoid(outputs)
        accuracy = torch.mean((mle == target_images).float())
        return Loss(nll=nll, accuracy=accuracy)


class ViTEncoderDecoder(model.ViTEncoder):
    def __init__(self, *, image_size, in_channels, out_channels, patch_size=4,
                 embed_dim=1024, num_layers=12, num_heads=12, hidden_dim=3072,
                 dropout=0.1, re_zero=True, device=None, dtype=None):
        super().__init__(image_size=image_size, channels=in_channels,
                         patch_size=patch_size, embed_dim=embed_dim,
                         num_layers=num_layers, num_heads=num_heads,
                         hidden_dim=hidden_dim, dropout=dropout,
                         re_zero=re_zero, device=device, dtype=dtype)
        self.patch_debedding = vit.PatchDebedding(image_size, patch_size, out_channels, embed_dim)

    def forward(self, images):
        patches = self.patch_embedding(images)
        tokens = self.encoder(patches)
        return self.patch_debedding(tokens)


class Adapter(nn.Module):
    def __init__(self, backend, nbits, h, w):
        super().__init__()
        self.adapt = nn.Conv2d(nbits, 3, kernel_size=1)
        self.backend = backend
        self.dims = h, w

    def forward(self, x):
        (*b, c, h, w) = x.shape
        assert h, w == self.dims
        x = self.adapt(x)
        x = self.backend(x)
        x = x['out'] if isinstance(x, Mapping) else x
        #if x.shape == (*b, 1, h, w):
        #    return x
        x = x.reshape((*b, 1, h, w))
        return x


@register_model()
def resnet101_dilate(num_classes, **kw):
    return get_model('resnet101', num_classes=num_classes, replace_stride_with_dilation=[False, True, True], **kw)


@register_model()
def vit_l_11_diy(num_classes, weights=None, **kw):
    from torchvision.models.vision_transformer import VisionTransformer  # type: ignore[import-untyped]
    # One class per pixel of a square image
    h = isqrt(num_classes)
    assert h*h == num_classes

    return VisionTransformer(
        num_classes=num_classes,
        image_size=h,
        patch_size=11,
        num_layers=24,
        num_heads=16,
        hidden_dim=1024,
        mlp_dim=4096,
        **kw,
    )


def _decoder_from_config(cfg: CNNConfig, nbits) -> nn.Module:
    assert cfg.image_shape is not None
    h, w, c = cfg.image_shape
    image_encoder = cfg.backbone

    if image_encoder == 'diy':
        from .diy import MegaModel
        return MegaModel(nbits)
    elif image_encoder == 'diy_vit':
        assert cfg.vit is not None
        return ViTEncoderDecoder(image_size=(h, w),
                                 in_channels=nbits,
                                 out_channels=1,
                                 embed_dim=cfg.embed_dim,
                                 re_zero=cfg.re_zero,
                                 patch_size=cfg.vit.patch_size,
                                 num_layers=cfg.vit.num_layers,
                                 num_heads=cfg.vit.num_heads,
                                 hidden_dim=cfg.vit.hidden_dim,
                                 dropout=cfg.vit.dropout)
    elif image_encoder == 'unet':
        from .unet import UNet
        return UNet(nbits, 1)
    elif image_encoder == 'unet_fpn':
        from .unet import UNetFPN
        return UNetFPN(nbits, 1)
    elif image_encoder == 'setr':
        from setr.SETR import SETR_Naive
        return SETR_Naive(h, 11, 4, 1, 1024, 16, 32, 1024, dropout_rate=0.1)
    else:
        if image_encoder == 'deeplab':
            backbone = torch.hub.load('pytorch/vision:v0.10.0', 'deeplabv3_resnet101', num_classes=1, pretrained=False)
        else:
            backbone = get_model(image_encoder, num_classes=h*w, weights=None)
        return Adapter(backbone, nbits, h, w)


def cnn_from_config(cfg: CNNConfig) -> CNN:
    nbits = 4
    decoder = _decoder_from_config(cfg, nbits)
    return CNN(decoder, nbits)
