"""NIReID RegNet dual-branch visual network, with the D08 spatial module."""
import copy
import math
import random

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import regnet_y_1_6gf


class BatchErasing(nn.Module):
    """Native per-image erasing draws from Python's training RNG."""

    def forward(self, images):
        batch, _, height, width = images.shape
        masks = torch.ones(batch, 1, height, width).to(images.device)
        for row in range(batch):
            if random.uniform(0, 1) <= .5:
                area = random.uniform(.02, .4) * (width * height)
                ratio = random.uniform(.3, 1 / .3)
                w = min(int(round(math.sqrt(area * ratio))), width)
                h = min(int(round(area / w)), height)
                y = random.randint(0, height - h)
                x = random.randint(0, width - w)
                masks[row, :, y:y + h, x:x + w] = 0
        return images * masks


class SpatialContrast(nn.Module):
    """SAM O5 uses three center-surround scales on the first branch."""

    def __init__(self, channels):
        super().__init__()
        self.strength = nn.Parameter(torch.full((1, channels, 1, 1), math.atanh(.005 / .1)))
        self.mixing = nn.Conv2d(3, 3, 1)
        nn.init.zeros_(self.mixing.weight)
        nn.init.zeros_(self.mixing.bias)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            value = x.float()
            scale = value.detach().square().mean((-2, -1), keepdim=True).add(1e-6).sqrt()
            details = torch.stack([
                value - F.avg_pool2d(value, k, stride=1, padding=k // 2, count_include_pad=False)
                for k in (3, 5, 9)
            ], dim=1)
            energy = details.abs().mean(2)
            energy = energy / energy.mean((-2, -1), keepdim=True).clamp_min(1e-6)
            weights = (energy + self.mixing(energy)).softmax(1)
            correction = (details * weights.unsqueeze(2)).sum(1)
            residual = .1 * self.strength.tanh() * scale * (correction / scale).tanh()
            return (value + residual).to(x.dtype)


class GlobalPool(nn.Module):
    """Preserve the native RMS (power 2) and max (power 1) operations."""

    def __init__(self, power):
        super().__init__()
        self.power = power
        self.pool = nn.AdaptiveAvgPool2d(1) if power == 2 else nn.AdaptiveMaxPool2d(1)

    def forward(self, x):
        return self.pool(x.pow(self.power)).pow(1 / self.power)


class ImageNetwork(nn.Module):
    def __init__(self, num_classes, backbone_state=None):
        super().__init__()
        backbone = regnet_y_1_6gf(weights=None)
        if backbone_state is not None:
            backbone.load_state_dict(backbone_state, strict=True)
        self.erasing = BatchErasing()
        self.stem = backbone.stem
        self.layer1 = backbone.trunk_output.block1
        self.layer2 = backbone.trunk_output.block2
        self.layer3 = backbone.trunk_output.block3
        stage = backbone.trunk_output.block4
        stage[0].proj[0].stride = (1, 1)
        stage[0].f.b[0].stride = (1, 1)
        self.branch_1 = copy.deepcopy(stage)
        self.branch_2 = copy.deepcopy(stage)
        self.stem.requires_grad_(False)
        self.pool_list = nn.ModuleList()
        self.feat_list = nn.ModuleList()
        self.bn_list = nn.ModuleList()
        self.class_list = nn.ModuleList()
        self.noise_class_list = nn.ModuleList()
        for i in range(5):
            self.pool_list.append(GlobalPool(2 if i < 2 else 1))
            feature = nn.Linear(888, 256, bias=False)
            nn.init.kaiming_normal_(feature.weight)
            self.feat_list.append(feature)
            bn = nn.BatchNorm1d(256)
            nn.init.normal_(bn.weight, mean=1., std=.1)
            nn.init.normal_(bn.bias, mean=0., std=.1)
            if i >= 2:
                bn.bias.requires_grad_(False)
            self.bn_list.append(bn)
            for classifiers in (self.class_list, self.noise_class_list):
                layer = nn.Linear(256, num_classes, bias=False)
                nn.init.normal_(layer.weight, std=.001)
                classifiers.append(layer)
        # The historical model allocated the unused noise classifiers too. This
        # preserves native initialization order and its exported state keys.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(2026)
            self.sam = SpatialContrast(stage[0].proj[0].in_channels)

    def forward(self, images):
        if self.training:
            images = self.erasing(images)
        trunk = self.layer3(self.layer2(self.layer1(self.stem(images))))
        first = self.branch_1(self.sam(trunk))
        second = self.branch_2(trunk)
        regions = [first, second, first, *second.chunk(2, dim=2)]
        features, scores = [], []
        for i, region in enumerate(regions):
            pooled = self.pool_list[i](region).flatten(1)
            bn = self.bn_list[i](self.feat_list[i](pooled))
            features.append(bn)
            if self.training:
                scores.append(self.class_list[i](bn))
        return (scores, features) if self.training else torch.cat(features, dim=1)
