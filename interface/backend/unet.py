"""U-Net and Attention U-Net, identical to model_architectures.py of the training notebook.

The layer names must stay exactly as they are: trained weights are loaded by name.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """(3x3 conv -> batch norm -> ReLU) x 2, optional dropout."""

    def __init__(self, c_in, c_out, dropout=0.0):
        super().__init__()
        layers = [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                  nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class AttentionGate(nn.Module):
    """Additive attention gate: the decoder signal g decides which skip-connection pixels x pass."""

    def __init__(self, c_g, c_x, c_inter):
        super().__init__()
        self.w_g = nn.Sequential(nn.Conv2d(c_g, c_inter, 1), nn.BatchNorm2d(c_inter))
        self.w_x = nn.Sequential(nn.Conv2d(c_x, c_inter, 1), nn.BatchNorm2d(c_inter))
        self.psi = nn.Sequential(nn.Conv2d(c_inter, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        alpha = self.psi(F.relu(self.w_g(g) + self.w_x(x)))
        return x * alpha


class UNet(nn.Module):
    """U-Net with 4 down-sampling steps; attention=True gives the Attention U-Net."""

    def __init__(self, in_channels=1, out_channels=1, base=32, dropout=0.0, attention=False):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.encoder = nn.ModuleList([ConvBlock(in_channels, c[0])] + [ConvBlock(c[i], c[i + 1]) for i in range(3)])
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(c[3], c[4], dropout)
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2) for i in reversed(range(4))])
        self.gates = (nn.ModuleList([AttentionGate(c[i], c[i], max(c[i] // 2, 1)) for i in reversed(range(4))])
                      if attention else None)
        self.decoder = nn.ModuleList([ConvBlock(2 * c[i], c[i]) for i in reversed(range(4))])
        self.head = nn.Conv2d(c[0], out_channels, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        pad_h, pad_w = (16 - h % 16) % 16, (16 - w % 16) % 16
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        skips = []
        for block in self.encoder:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for level, skip in enumerate(reversed(skips)):
            x = self.decode(level, x, skip)
        return self.head(x)[..., :h, :w]

    def decode(self, level, x, skip):
        """One decoder step: upsample, gate the skip connection (Attention U-Net), concatenate, two convolutions."""
        x = self.up[level](x)
        if self.gates is not None:
            skip = self.gates[level](x, skip)
        return self.decoder[level](torch.cat([skip, x], dim=1))
