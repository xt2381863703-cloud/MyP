import math
from dataclasses import dataclass

import numpy as np
import torch

from data_init.radar_hardware import C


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


class Imager:
    def __init__(self, config, sweep, device):
        radar, grid = config["radar"], config["imaging"]
        self.echo = torch.as_tensor(sweep.echo, device=device)
        self.tx = torch.as_tensor(sweep.tx, device=device, dtype=torch.float32)
        self.rx = torch.as_tensor(sweep.rx, device=device, dtype=torch.float32)
        self.heading = torch.nn.functional.normalize(
            torch.as_tensor(sweep.heading[..., :2], device=device, dtype=torch.float32), dim=-1
        )
        self.azimuth = torch.arange(grid["azimuth_bins"], device=device) * (2 * math.pi / grid["azimuth_bins"])
        elevation_limit = math.radians(grid["elevation_limit_deg"])
        self.elevation = torch.linspace(-elevation_limit, elevation_limit, grid["elevation_bins"], device=device)
        self.ranges = torch.as_tensor(np.arange(
            grid["range_min_m"], grid["range_max_m"] + 1e-9, grid["range_step_m"], dtype=np.float32
        ), device=device)
        self.fft_size = grid["fft_size"]
        self.block = grid["range_block_bins"]
        self.beam_limit = math.radians(grid["beam_half_width_deg"])
        self.slope = radar["slope_hz_s"]
        self.sample_rate = radar["sample_rate_hz"]
        self.samples = radar["adc_samples"]
        self.mid_sample = (self.samples - 1) / 2
        self.frequency = radar["start_hz"] + self.slope * (radar["adc_start_s"] + self.mid_sample / self.sample_rate)
        self.phase = torch.deg2rad(torch.as_tensor(radar["channel_phase_deg"], device=device, dtype=torch.float32))
        self.phase = torch.polar(torch.ones_like(self.phase), -self.phase).reshape(*self.rx.shape[1:3], 1)
        self.window = torch.hann_window(self.samples, periodic=False, device=device)
        bins = torch.arange(self.fft_size // 2 + 1, device=device, dtype=torch.float64)
        self.fft_centre = torch.polar(torch.ones_like(bins), bins * (2 * math.pi * self.mid_sample / self.fft_size))
        self.fft_centre = self.fft_centre.to(torch.complex64)
        self.apertures = self.find_apertures()

    def spectrum(self, echo):
        values = (echo - echo.mean(dim=-1, keepdim=True)) * self.window
        values = torch.fft.fft(values, n=self.fft_size)[..., :self.fft_size // 2 + 1]
        return values * self.fft_centre * self.phase / self.window.sum()

    def find_apertures(self):
        horizontal = torch.stack((self.azimuth.sin(), self.azimuth.cos()), dim=-1)
        # A ray interval intersects the antenna's two horizontal half-planes only
        # when at least one endpoint is on the inner side of each plane.
        bounds = horizontal[:, None, :] * torch.stack((
            self.ranges[0] * self.elevation.cos().min(), self.ranges[-1],
        ))[None, :, None]
        sight = bounds[:, None, None] - self.tx[None, :, :, None, :2]
        forward = (sight * self.heading[None, :, :, None]).sum(dim=-1)
        lateral = sight[..., 0] * self.heading[None, :, :, None, 1] - sight[..., 1] * self.heading[None, :, :, None, 0]
        width = math.tan(self.beam_limit) * forward
        valid = ((width - lateral).amax(dim=-1) > 0) & ((width + lateral).amax(dim=-1) > 0)
        azimuth_rows, frame_rows = torch.where(valid.any(dim=-1))
        counts = torch.bincount(azimuth_rows, minlength=len(self.azimuth)).tolist()
        return list(frame_rows.split(counts))

    def rays(self, azimuth, elevations):
        angle = self.azimuth[azimuth]
        cos = elevations.cos()
        return torch.stack((angle.sin() * cos, angle.cos() * cos, elevations.sin()), dim=-1)

    def contributions(self, spectrum, points, frames):
        tx_delta = points[None, None] - self.tx[frames, :, None]
        rx_delta = points[None, None, None] - self.rx[frames, :, :, None]
        tx_dist = torch.linalg.vector_norm(tx_delta, dim=-1)
        rx_dist = torch.linalg.vector_norm(rx_delta, dim=-1)
        delay = (tx_dist[:, :, None] + rx_dist) / C
        coordinate = delay * (self.slope * self.fft_size / self.sample_rate)
        lower = coordinate.floor().long().clamp(0, spectrum.shape[-1] - 2)
        fraction = (coordinate - lower).clamp(0, 1)
        samples = spectrum[frames]
        value = samples.gather(-1, lower) * (1 - fraction) + samples.gather(-1, lower + 1) * fraction
        # The FFT is rotated to ADC mid-sample before fractional-bin interpolation.
        phase = -2 * math.pi * delay * (self.frequency - 0.5 * self.slope * delay)
        value = value * torch.polar(torch.ones_like(phase), phase)
        forward = (tx_delta[..., :2] * self.heading[frames, :, None]).sum(dim=-1)
        lateral = tx_delta[..., 0] * self.heading[frames, :, None, 1] - tx_delta[..., 1] * self.heading[frames, :, None, 0]
        angle = torch.atan2(lateral.abs(), forward)
        taper = (1 + torch.cos(math.pi * (angle / self.beam_limit).clamp(max=1))) / 2
        taper = taper * (tx_dist > 0.05) * (coordinate.amax(dim=2) < spectrum.shape[-1] - 1)
        weight = taper.mean(dim=1)
        frame_echo = (value.mean(dim=2) * taper).mean(dim=1)
        return frame_echo, weight, tx_dist.mean(dim=1), angle.mean(dim=1)

    def image(self, spectrum, azimuths, elevations=None, ranges=None):
        elevations = self.elevation if elevations is None else elevations
        ranges = self.ranges if ranges is None else ranges
        images = []
        for azimuth in azimuths:
            frames = self.apertures[azimuth]
            if not len(frames):
                images.append(spectrum.real.new_zeros((len(elevations), len(ranges))))
                continue
            directions = self.rays(azimuth, elevations)
            blocks = []
            for distances in ranges.split(self.block):
                points = (directions[:, None, :] * distances[None, :, None]).flatten(0, 1)
                echo, weight, _, _ = self.contributions(spectrum, points, frames)
                amplitude = echo.sum(0).abs() / weight.sum(0).clamp_min(EPS)
                blocks.append(amplitude.reshape(len(elevations), len(distances)))
            images.append(torch.cat(blocks, dim=1))
        return torch.stack(images)

    @torch.no_grad()
    def scattering(self, spectrum, settings):
        azimuths = range(0, len(self.azimuth), settings["azimuth_stride"])
        elevation = self.elevation[::settings["elevation_stride"]]
        ranges = self.ranges[::settings["range_stride"]]
        amplitude = self.image(spectrum, azimuths, elevation, ranges)
        left = torch.nn.functional.pad(amplitude[..., :-1], (1, 0), value=-1)
        right = torch.nn.functional.pad(amplitude[..., 1:], (0, 1), value=-1)
        background = amplitude.median(dim=-1, keepdim=True).values.clamp_min(EPS)
        peaks = (amplitude > left) & (amplitude >= right) & (amplitude >= settings["min_peak_to_background"] * background)
        count = min(settings["peaks_per_ray"], len(ranges))
        peaks_amp, peaks_index = amplitude.masked_fill(~peaks, 0).topk(count, dim=-1)
        # Accumulate observations in ADC-frame / native-FFT-bin coordinates.
        features = amplitude.new_zeros((len(self.echo) * self.samples, len(SCATTER_FEATURES)))
        weights = amplitude.new_zeros(len(features))
        points_out, normals, strengths, spreads, coverages, confidences = [], [], [], [], [], []
        for row, azimuth in enumerate(azimuths):
            frames = self.apertures[azimuth]
            if not len(frames):
                continue
            elev_idx, peak_idx = torch.where(peaks_amp[row] > 0)
            if not len(elev_idx):
                continue
            point_range = ranges[peaks_index[row, elev_idx, peak_idx]]
            points = self.rays(azimuth, elevation[elev_idx]) * point_range[:, None]
            echo, window, distance, beam_angle = self.contributions(spectrum, points, frames)
            total = echo.sum(dim=0)
            coherence = total.abs() / echo.abs().sum(dim=0).clamp_min(EPS)
            direction = torch.nn.functional.normalize(self.tx[frames].mean(dim=1)[:, None] - points[None], dim=-1)
            projection = (echo * total.conj()).real / total.abs().clamp_min(EPS)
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
            gain = torch.cos(beam_angle).square().clamp_min(0.5)
            strength = (echo.abs() * distance.square() / gain * observation).sum(dim=0)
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
            positions = distance * (2 * self.slope * self.samples / (C * self.sample_rate))
            lower = positions.floor().long().clamp(0, self.samples - 2)
            part = (positions - lower).clamp(0, 1)
            for bins, contribution in ((lower, 1 - part), (lower + 1, part)):
                factor = (support * contribution).flatten()
                indices = (frames[:, None] * self.samples + bins).flatten()
                weights.index_add_(0, indices, factor)
                features.index_add_(0, indices, descriptors.flatten(0, 1) * factor[:, None])
        conditioning = (features / weights[:, None].clamp_min(EPS)).reshape(len(self.echo), self.samples, -1)
        values = (points_out, normals, strengths, spreads, coverages, confidences)
        return Scattering(conditioning, *(
            torch.cat(items) if items else amplitude.new_empty((0,) + shape)
            for items, shape in zip(values, ((3,), (3,), (), (), (), ()))
        ))


def radar_grid(imager, sweep):
    return {
        "azimuth_rad": imager.azimuth.cpu().numpy(),
        "elevation_rad": imager.elevation.cpu().numpy(),
        "range_m": imager.ranges.cpu().numpy(),
        "origin_world_m": sweep.origin_world,
        "rotation_world_from_grid": sweep.rotation_world,
        "sweep_interval_ns": sweep.interval,
    }
