"""The neural networks.

A U-Net has two halves.
    going down: squeeze the image smaller and smaller to work out WHAT is in it
    going up:   blow it back up to full size to say WHERE it is, pixel by pixel
The trick is the skip connections. On the way up, each level gets a copy of the sharp
picture from the same level on the way down, so the fine edges are not lost.

I wrote two versions:
    UNet        everything from scratch
    ResNetUNet  same idea, but the "going down" half is a ResNet34 that already learned
                to see edges and textures from a million normal photos (transfer learning)
"""

import torch
import torch.nn as nn
from torchvision.models import ResNet34_Weights, resnet34


class DoubleConv(nn.Module):
    """Two rounds of: look at 3x3 neighbourhoods, normalize, keep the positive part."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    """One step up: double the size, glue the skip connection on, then DoubleConv."""

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv(out_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)   # stack the two along the channel axis
        return self.conv(x)


class UNet(nn.Module):
    """Plain U-Net. 4 MRI scans in, 3 tumor masks out."""

    def __init__(self, in_channels=4, out_channels=3, base_channels=32):
        super().__init__()
        c = base_channels
        self.pool = nn.MaxPool2d(2)   # halves height and width

        # going down: 192 -> 96 -> 48 -> 24 -> 12 pixels, with more channels each time
        self.down1 = DoubleConv(in_channels, c)
        self.down2 = DoubleConv(c, c * 2)
        self.down3 = DoubleConv(c * 2, c * 4)
        self.down4 = DoubleConv(c * 4, c * 8)
        self.bottleneck = DoubleConv(c * 8, c * 16)

        # going up: back to 192
        self.up4 = Up(c * 16, c * 8, c * 8)
        self.up3 = Up(c * 8, c * 4, c * 4)
        self.up2 = Up(c * 4, c * 2, c * 2)
        self.up1 = Up(c * 2, c, c)

        # 1x1 conv = one score per region for every pixel
        self.head = nn.Conv2d(c, out_channels, kernel_size=1)

        self.cam_layer = self.bottleneck   # the layer Grad-CAM looks at

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(self.pool(d1))
        d3 = self.down3(self.pool(d2))
        d4 = self.down4(self.pool(d3))
        x = self.bottleneck(self.pool(d4))

        x = self.up4(x, d4)
        x = self.up3(x, d3)
        x = self.up2(x, d2)
        x = self.up1(x, d1)
        # raw scores (logits). sigmoid turns them into probabilities later
        return self.head(x)


class ResNetUNet(nn.Module):
    """U-Net whose "going down" half is a pretrained ResNet34."""

    def __init__(self, in_channels=4, out_channels=3, pretrained=True):
        super().__init__()
        net = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)

        # ResNet expects 3 colour channels (red, green, blue) but I have 4 MRI scans,
        # so I swap the first layer for one that takes 4 and reuse the old weights.
        old = net.conv1
        net.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained:
            with torch.no_grad():
                net.conv1.weight[:, :3] = old.weight
                net.conv1.weight[:, 3:] = old.weight.mean(dim=1, keepdim=True)

        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)   # 64 channels, 1/2 size
        self.pool = net.maxpool
        self.layer1 = net.layer1   # 64 channels,  1/4 size
        self.layer2 = net.layer2   # 128 channels, 1/8 size
        self.layer3 = net.layer3   # 256 channels, 1/16 size
        self.layer4 = net.layer4   # 512 channels, 1/32 size

        self.up4 = Up(512, 256, 256)
        self.up3 = Up(256, 128, 128)
        self.up2 = Up(128, 64, 64)
        self.up1 = Up(64, 64, 64)
        # the stem already halved the image once, so one more doubling with no skip
        self.final_up = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.final_conv = DoubleConv(32, 32)
        self.head = nn.Conv2d(32, out_channels, kernel_size=1)

        self.cam_layer = self.layer4

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.layer1(self.pool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        x = self.layer4(s3)

        x = self.up4(x, s3)
        x = self.up3(x, s2)
        x = self.up2(x, s1)
        x = self.up1(x, s0)
        x = self.final_conv(self.final_up(x))
        return self.head(x)


def build_model(model_cfg, pretrained=None):
    """Make the model the config asks for."""
    name = model_cfg["name"]
    if name == "unet":
        return UNet(base_channels=model_cfg.get("base_channels", 32))
    if name == "resnet_unet":
        use_pretrained = model_cfg.get("pretrained", True) if pretrained is None else pretrained
        return ResNetUNet(pretrained=use_pretrained)
    raise ValueError(f"unknown model name: {name}")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
