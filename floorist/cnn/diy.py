import torch
from torch import nn


def MegaConv(in_channels, out_channels, kernel_size, stride=1):
    """(convolution => [BN] => ReLU)"""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(inplace=True),
    )


def MegaConvTranspose(in_channels, out_channels, kernel_size, stride=1):
    """(transpconv => [BN] => ReLU)"""
    return nn.Sequential(
        nn.ConvTranspose2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(inplace=True),
    )


def DoubleMegaConv(in_channels, out_channels, kernel_size, stride):
    return (MegaConv( in_channels, out_channels, kernel_size=kernel_size, stride=stride),
            MegaConv(out_channels, out_channels, kernel_size=kernel_size, stride=1))


def DoubleMegaConvTranspose(in_channels, out_channels, kernel_size, stride):
    return (MegaConvTranspose(in_channels,  in_channels, kernel_size=kernel_size, stride=1),
            MegaConvTranspose(in_channels, out_channels, kernel_size=kernel_size, stride=2))


class MegaModel(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        hparams = [(None, 64), (11, 128), (6, 256), (4, 512)]
        #hparams = [(None, 256), (11, 512), (6, 1024), (4, 2048)]
        (_,  K1, K2, K3), (C0, C1, C2, C3) = zip(*hparams)
        self.down = nn.ModuleList([
            MegaConv(in_channels, C0, kernel_size=1),
            *DoubleMegaConv(C0, C1, kernel_size=K1, stride=2),
            *DoubleMegaConv(C1, C2, kernel_size=K2, stride=2),
            *DoubleMegaConv(C2, C3, kernel_size=K3, stride=2),
        ])
        layer = nn.TransformerEncoderLayer(d_model=512, nhead=8, batch_first=True)
        self.mid = nn.TransformerEncoder(layer, num_layers=6)
        self.up = nn.ModuleList([
            *DoubleMegaConvTranspose(C3, C2, kernel_size=K3, stride=2),
            *DoubleMegaConvTranspose(C2, C1, kernel_size=K2, stride=2),
            *DoubleMegaConvTranspose(C1, C0, kernel_size=K1, stride=2),
        ])
        self.alphas = nn.Parameter(torch.zeros(1 + len(self.up)))
        self.outc = nn.Conv2d(C0, 1, kernel_size=1)

    def features(self, x):

        # Down path
        ys = [(x := mod(x)) for mod in self.down]

        # Transformer block
        b, c, h, w = x.shape
        x = x.reshape(b, c, h*w).transpose(2, 1)
        x = x + self.alphas[0] * self.mid(x)
        x = x.transpose(2, 1).reshape(b, c, h, w)

        # Up path
        zs = [(x := y + alpha * mod(x)) for y, alpha, mod in zip(ys[::-1][1:], self.alphas[1:], self.up)]
        x = self.outc(x)

        return ys, zs, x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, x = self.features(x)
        return x
