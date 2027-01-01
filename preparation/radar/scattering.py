import math
from dataclasses import dataclass

import torch


EPS = 1e-8
SCATTER_FEATURES = (
    "log_relative_amplitude", "angular_spread_rad", "view_span_rad", "confidence", "incidence_cosine",
)


@dataclass
class Scattering:
    conditioning: torch.Tensor
    points: torch.Tensor
    normals: torch.Tensor
    relative_amplitude: torch.Tensor
    angular_spread: torch.Tensor
    view_span: torch.Tensor
    confidence: torch.Tensor


def _point_echo(imager, echo, frames, taper, directions, ranges):
    projection = imager.antenna_position_sum[frames] @ directions.T
    phase = projection.unsqueeze(-1) * imager.wavenumber - ranges[:, None] * imager.range_phase
    steering = torch.polar(torch.ones_like(phase), phase)
    response = (echo[frames].unsqueeze(-2) * steering).sum(dim=-1).mean(dim=2)
    return (response * taper.unsqueeze(-1)).mean(dim=1)


@torch.no_grad()
def extract_scattering(imager, echo, settings):
    azimuths = range(0, len(imager.azimuth), settings["azimuth_stride"])
    elevation = imager.elevation[::settings["elevation_stride"]]
    ranges = imager.ranges[::settings["range_stride"]]
    amplitude = imager.image(echo, azimuths, elevation, ranges)
    left = torch.nn.functional.pad(amplitude[..., :-1], (1, 0), value=-1)
    right = torch.nn.functional.pad(amplitude[..., 1:], (0, 1), value=-1)
    background = amplitude.median(dim=-1, keepdim=True).values.clamp_min(EPS)
    peaks = (amplitude > left) & (amplitude >= right) & (amplitude >= settings["min_peak_to_background"] * background)
    count = min(settings["peaks_per_ray"], len(ranges))
    peaks_amp, peaks_index = amplitude.masked_fill(~peaks, 0).topk(count, dim=-1)
    # Accumulate observations in ADC-frame / native-FFT-bin coordinates.
    features = amplitude.new_zeros((len(imager.echo) * imager.samples, len(SCATTER_FEATURES)))
    weights = amplitude.new_zeros(len(features))
    points_out, normals, strengths, spreads, coverages, confidences = [], [], [], [], [], []
    for row, azimuth in enumerate(azimuths):
        frames, taper = imager.apertures[azimuth]
        if not len(frames):
            continue
        elev_idx, peak_idx = torch.where(peaks_amp[row] > 0)
        if not len(elev_idx):
            continue
        point_range = ranges[peaks_index[row, elev_idx, peak_idx]]
        rays = imager.rays(azimuth, elevation[elev_idx])
        points = rays * point_range[:, None]
        response = _point_echo(imager, echo, frames, taper, rays, point_range)
        window = taper.mean(dim=1, keepdim=True)
        tx = imager.tx[frames]
        offset = points - tx[..., None, :]
        distance = torch.linalg.vector_norm(offset, dim=-1).mean(dim=1)
        horizontal = torch.nn.functional.normalize(offset[..., :2], dim=-1)
        beam_cosine = (horizontal * imager.heading[frames].unsqueeze(2)).sum(dim=-1).mean(dim=1)
        total = response.sum(dim=0)
        coherence = total.abs() / response.abs().sum(dim=0).clamp_min(EPS)
        direction = torch.nn.functional.normalize(tx.mean(dim=1)[:, None] - points[None], dim=-1)
        projection = (response * total.conj()).real / total.abs().clamp_min(EPS)
        vote = (projection[..., None] * direction).sum(dim=0)
        normal = torch.nn.functional.normalize(vote, dim=-1)
        consistency = torch.linalg.vector_norm(vote, dim=-1) / projection.abs().sum(dim=0).clamp_min(EPS)
        incidence = (direction * normal[None]).sum(dim=-1).clamp(-1, 1)
        observation = window > 0.1
        # Direction dispersion describes observed coverage, including weak returns.
        centre = torch.nn.functional.normalize((direction * observation[..., None]).sum(dim=0), dim=-1)
        offset = torch.acos((direction * centre[None]).sum(dim=-1).clamp(-1, 1))
        span = 2 * offset.masked_fill(~observation, 0).amax(dim=0)
        positive = projection.clamp_min(0) * observation
        angular = torch.acos(incidence)
        spread = ((positive * angular.square()).sum(dim=0) / positive.sum(dim=0).clamp_min(EPS)).sqrt()
        # The correction is a relative point-return proxy, using an approximate angular gain.
        gain = beam_cosine.square().clamp_min(0.5)
        strength = (response.abs() * distance.square() / gain * observation).sum(dim=0)
        strength = strength / (window * observation).sum(dim=0).clamp_min(EPS)
        confidence = coherence * consistency * (span / math.radians(settings["min_view_span_deg"])).clamp(max=1)
        keep = (coherence >= settings["min_coherence"]) & (observation.sum(0) >= 3) & (confidence > 0)
        points_out.append(points[keep])
        normals.append(normal[keep])
        strengths.append(strength[keep])
        spreads.append(spread[keep])
        coverages.append(span[keep])
        confidences.append(confidence[keep])
        normalized = torch.stack((torch.log1p(1000 * strength), spread, span, confidence), dim=-1)
        descriptors = torch.cat((normalized.expand(len(frames), -1, -1), incidence[..., None]), dim=-1)
        support = window * confidence * keep
        positions = distance * (imager.range_to_bin * imager.samples)
        lower = positions.floor().long().clamp(0, imager.samples - 2)
        part = (positions - lower).clamp(0, 1)
        for bins, contribution in ((lower, 1 - part), (lower + 1, part)):
            factor = (support * contribution).flatten()
            indices = (frames[:, None] * imager.samples + bins).flatten()
            weights.index_add_(0, indices, factor)
            features.index_add_(0, indices, descriptors.flatten(0, 1) * factor[:, None])
    conditioning = (features / weights[:, None].clamp_min(EPS)).reshape(len(imager.echo), imager.samples, -1)
    values = (points_out, normals, strengths, spreads, coverages, confidences)
    return Scattering(conditioning, *(
        torch.cat(items) if items else amplitude.new_empty((0,) + shape)
        for items, shape in zip(values, ((3,), (3,), (), (), (), ()))
    ))
