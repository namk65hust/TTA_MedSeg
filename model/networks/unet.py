# coding=utf-8
"""ResNet50-UNet — a pretrained-encoder UNet baseline.

A standard UNet whose encoder is a torchvision ResNet-50 with ImageNet-pretrained
weights (equivalent to segmentation_models_pytorch's Unet(encoder_name='resnet50',
encoder_weights='imagenet')), and a UNet decoder with skip connections up to full
input resolution. Used as the Phase-1 (segmentation-only) model for the UNet track,
mirroring the TransUNet Phase-1 recipe (0.5*CE + 0.5*Dice). Output is (B, n_classes,
H, W); grayscale inputs are replicated to 3 channels.

ResNet-50 encoder feature widths (input 224):
  stem 64 /2 | layer1 256 /4 | layer2 512 /8 | layer3 1024 /16 | layer4 2048 /32
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class _ConvBNReLU(nn.Sequential):
    def __init__(self, in_ch, out_ch):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))


class _DecoderBlock(nn.Module):
    """Upsample x2, concat the encoder skip, then two conv-bn-relu."""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv1 = _ConvBNReLU(in_ch + skip_ch, out_ch)
        self.conv2 = _ConvBNReLU(out_ch, out_ch)

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:               # size-safe (non-224 inputs)
                x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.conv2(self.conv1(x))


class ResNet50UNet(nn.Module):
    def __init__(self, n_classes=2, pretrained=True):
        super().__init__()
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        enc = torchvision.models.resnet50(weights=weights)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)   # 64,   /2
        self.pool = enc.maxpool                                    #       /4
        self.layer1 = enc.layer1                                   # 256,  /4
        self.layer2 = enc.layer2                                   # 512,  /8
        self.layer3 = enc.layer3                                   # 1024, /16
        self.layer4 = enc.layer4                                   # 2048, /32
        self.d4 = _DecoderBlock(2048, 1024, 256)                   # ->/16 + e3
        self.d3 = _DecoderBlock(256, 512, 128)                     # ->/8  + e2
        self.d2 = _DecoderBlock(128, 256, 64)                      # ->/4  + e1
        self.d1 = _DecoderBlock(64, 64, 32)                        # ->/2  + e0
        self.d0 = _DecoderBlock(32, 0, 16)                         # ->/1  (no skip)
        self.head = nn.Conv2d(16, n_classes, kernel_size=1)

    def forward(self, x):
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        e0 = self.stem(x)                 # 64,   /2
        e1 = self.layer1(self.pool(e0))   # 256,  /4
        e2 = self.layer2(e1)              # 512,  /8
        e3 = self.layer3(e2)              # 1024, /16
        e4 = self.layer4(e3)              # 2048, /32
        d = self.d4(e4, e3)
        d = self.d3(d, e2)
        d = self.d2(d, e1)
        d = self.d1(d, e0)
        d = self.d0(d, None)
        return self.head(d)
