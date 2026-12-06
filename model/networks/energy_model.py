# coding=utf-8
"""Shape energy model for PTEA (Zhang et al., ICCV 2025, "Progressive Test Time
Energy Adaptation for Medical Image Segmentation", github Voldemort108X/pttea_seg).

A fully-convolutional patch-wise energy network g_phi: it takes a softmax
segmentation probability map (num_classes ch, HxW) and outputs a K x K grid of
per-patch energy logits. sigmoid(output) = P(patch is in-distribution / plausible
shape); low logit = out-of-distribution. Ported from models/energy.py
(ShapeEnergyModel) as a plain nn.Module. For 224x224 input use patch_size=14
(=> n_downsample 16 => 4 stride-2 convs => 14x14 energy grid).
"""
import torch.nn as nn


class ShapeEnergyModel(nn.Module):
    def __init__(self, inshape=(224, 224), num_classes=2, patch_size=14):
        super().__init__()
        self.num_classes = num_classes
        n_downsample = inshape[0] // patch_size   # 224//14 = 16
        if n_downsample == 16:                    # patch grid 14x14 for 224
            self.features = nn.Sequential(
                nn.Conv2d(num_classes, 64, 5, stride=2, padding=2), nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(64, 128, 5, stride=2, padding=2), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(128, 256, 5, stride=2, padding=2), nn.BatchNorm2d(256), nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(256, 512, 5, stride=2, padding=2), nn.BatchNorm2d(512), nn.LeakyReLU(0.2, inplace=True),
            )
            self.classifier_head = nn.Conv2d(512, 1, 3, stride=1, padding=1)
        elif n_downsample == 8:                   # patch grid 28x28 for 224
            self.features = nn.Sequential(
                nn.Conv2d(num_classes, 64, 5, stride=2, padding=2), nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(64, 128, 5, stride=2, padding=2), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(128, 256, 5, stride=2, padding=2), nn.BatchNorm2d(256), nn.LeakyReLU(0.2, inplace=True),
            )
            self.classifier_head = nn.Conv2d(256, 1, 3, stride=1, padding=1)
        else:
            raise ValueError('unsupported n_downsample={} (inshape {}, patch_size {})'.format(
                n_downsample, inshape, patch_size))

    def forward(self, x):
        return self.classifier_head(self.features(x))   # (B, 1, K, K) energy logits
