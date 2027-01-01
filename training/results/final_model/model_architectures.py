"""Trained segmentation models: U-Net, Attention U-Net and ResNet34 U-Net (one input channel, one output logit)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """(3x3 convolution -> batch norm -> ReLU) x 2, optional dropout."""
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
        return x * self.psi(F.relu(self.w_g(g) + self.w_x(x)))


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
        x = F.pad(x, (0, (16 - w % 16) % 16, 0, (16 - h % 16) % 16))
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


class DecoderBlock(nn.Module):
    """Upsample x2, concatenate the encoder features (if any), then two 3x3 convolutions."""
    def __init__(self, c_in, c_skip, c_out):
        super().__init__()
        self.conv = ConvBlock(c_in + c_skip, c_out)

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ResNet34UNet(nn.Module):
    """U-Net whose encoder is a ResNet34 (ImageNet weights adapted to one grayscale channel)."""
    def __init__(self, dropout=0.0, pretrained=True):
        super().__init__()
        import torchvision
        resnet = torchvision.models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
        conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
        conv1.weight.data = resnet.conv1.weight.data.sum(dim=1, keepdim=True)   # grey image: R = G = B
        self.stem = nn.Sequential(conv1, resnet.bn1, resnet.relu)               # 1/2,  64 channels
        self.pool = resnet.maxpool
        self.layer1, self.layer2 = resnet.layer1, resnet.layer2                 # 1/4 64, 1/8 128
        self.layer3, self.layer4 = resnet.layer3, resnet.layer4                 # 1/16 256, 1/32 512
        self.dropout = nn.Dropout2d(dropout)
        self.dec4 = DecoderBlock(512, 256, 256)
        self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128, 64, 64)
        self.dec1 = DecoderBlock(64, 64, 32)
        self.dec0 = DecoderBlock(32, 0, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        x = F.pad(x, (0, (32 - w % 32) % 32, 0, (32 - h % 32) % 32))
        s0 = self.stem(x)
        s1 = self.layer1(self.pool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        x = self.dropout(self.layer4(s3))
        x = self.dec1(self.dec2(self.dec3(self.dec4(x, s3), s2), s1), s0)
        return self.head(self.dec0(x))[..., :h, :w]


def build_model(arch, dropout=0.0, pretrained=False, base=32):
    if arch == "resnet34_unet":
        return ResNet34UNet(dropout, pretrained)
    if arch in ("unet", "attention_unet"):
        return UNet(base=base, dropout=dropout, attention=arch == "attention_unet")
    raise ValueError(f"unknown architecture: {arch}")
