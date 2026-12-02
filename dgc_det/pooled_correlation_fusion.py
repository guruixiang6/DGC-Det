"""DGCF center-referenced alignment for the stride-16 to stride-8 path."""

import math
import torch
import torch.nn.functional as F
from torch import nn

from .local_correlation_fusion import center_competition_weights, match_probabilities, neighborhood


class PooledLocalCorrelation(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.query = nn.Conv2d(channels, 16, 1, bias=False)
        self.key = nn.Conv2d(channels, 16, 1, bias=False)
        self.gate_logit = nn.Parameter(torch.tensor(math.log(.1 / .9)).expand(channels).clone())

    def forward(self, deep, lateral, upsampled):
        batch, channels, height, width = deep.shape
        if lateral.shape[-2:] != (2 * height, 2 * width):
            raise ValueError('Pooled local correlation requires aligned 2:1 feature grids')

        # Eq. (4): pool the stride-8 features before learning descriptors.
        pooled = F.avg_pool2d(lateral, kernel_size=2, stride=2)
        queries = self.query(pooled).flatten(2).transpose(1, 2).unsqueeze(-2)
        candidates = neighborhood(self.key(deep))
        valid = neighborhood(deep.new_ones(1, 1, height, width)).transpose(-1, -2).bool()
        # Eq. (5–6): retain only neighbors that beat the center score.
        weights = center_competition_weights(match_probabilities(queries, candidates, valid))
        center = deep.flatten(2).transpose(1, 2).unsqueeze(-2)
        residual = weights @ neighborhood(deep) - weights.sum(-1, keepdim=True) * center
        residual = residual.squeeze(-2).transpose(1, 2).reshape(batch, channels, height, width)
        # Eq. (7): gate the residual before nearest-neighbor upsampling.
        gain = self.gate_logit.sigmoid().reshape(1, -1, 1, 1)
        return upsampled + F.interpolate(gain * residual, scale_factor=2., mode='nearest')
