"""Local descriptor matching and center-referenced weights (Eq. 4–6)."""

import torch
import torch.nn.functional as F


def neighborhood(features):
    batch, channels, height, width = features.shape
    return F.unfold(features, kernel_size=3, padding=1).reshape(
        batch, channels, 9, height * width).permute(0, 3, 2, 1)


def match_probabilities(queries, candidates, valid):
    queries = F.normalize(queries, dim=-1, eps=1e-6)
    candidates = F.normalize(candidates, dim=-1, eps=1e-6)
    similarity = torch.matmul(queries, candidates.transpose(-1, -2)) / .2
    return similarity.masked_fill(~valid, -torch.inf).softmax(dim=-1)


def center_competition_weights(probabilities):
    return (probabilities - probabilities[..., 4:5]).clamp_min(0)
