"""LiDAR supervision for echo enhancement."""

import numpy as np
import torch

from ..learning.lidar import boundary_pairs as boundary_pairs, image_metrics as image_metrics, lidar_depth as lidar_depth


def geometry_loss(image, baseline, target, edge, ranges, settings):
    spacing = ranges[1] - ranges[0]
    distance = (ranges - target[..., None]) / spacing
    near = distance.abs() <= 1.75
    floor = baseline.median(dim=-1, keepdim=True).values.clamp_min(1e-7)
    local_peak = baseline.masked_fill(~near, 0).amax(dim=-1)
    evidence = (local_peak >= settings["min_peak_to_background"] * floor[..., 0]) & (
        local_peak >= settings["min_peak_fraction"] * baseline.amax(dim=-1)
    )
    valid = torch.isfinite(target) & evidence
    if not torch.any(valid):
        return None, 0
    distance, visible, measured = distance[valid], image[valid], baseline[valid]
    noise = floor[valid]
    usable = distance <= 2.5
    distribution = torch.exp(-0.5 * distance.square() / 0.65**2) * usable
    distribution = distribution / distribution.sum(dim=-1, keepdim=True)
    scale = ((visible * usable).sum(dim=-1, keepdim=True) / usable.sum(dim=-1, keepdim=True)).clamp_min(1e-8)
    logits = (2 * torch.log1p(visible / scale)).masked_fill(~usable, -1e4)
    contour = -(distribution * torch.log_softmax(logits, dim=-1)).sum(dim=-1)
    # Compare the supported surface to measured competing peaks. The network
    # can raise the surface response while retaining separate returns behind it.
    surface = (visible * torch.exp(-0.25 * distance.square())).amax(dim=-1)
    competing_peak = measured.masked_fill(distance.abs() <= 2.5, 0).amax(dim=-1)
    peak_ranking = torch.nn.functional.softplus(
        torch.log(competing_peak + noise[:, 0]) - torch.log(surface + noise[:, 0])
    )
    behind = (distance > 2.5) & (measured >= 2 * noise)
    relative_change = (torch.log(visible + noise) - torch.log(measured + noise)).abs()
    retention = (relative_change * behind).sum(dim=-1) / behind.sum(dim=-1).clamp_min(1)
    loss = contour + 1.5 * peak_ranking + 0.5 * retention
    weight = 1 + edge[valid]
    return (loss * weight).sum() / weight.sum(), int(valid.sum())


def registration_support(amplitude, target, ranges):
    valid = np.isfinite(target)
    if not valid.any():
        raise ValueError("电机角度拟合缺少有效激光几何")
    matching = np.abs(ranges - target[..., None]) <= 0.12
    peak = np.max(np.where(matching, amplitude, 0), axis=-1)
    strongest = amplitude.max(axis=-1).clip(min=1e-8)
    return float(np.mean((peak / strongest)[valid]))
