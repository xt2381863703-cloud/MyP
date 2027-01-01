import math

import numpy as np
import torch

from data_init.radar_hardware import C

from .scattering import EPS, extract_scattering
from .scattering import SCATTER_FEATURES as SCATTER_FEATURES, Scattering as Scattering


IMAGING_METHOD = "cylindrical_beamforming"


class Imager:
    def __init__(self, config, sweep, device):
        radar, grid = config["radar"], config["imaging"]
        self.echo = torch.as_tensor(sweep.echo, device=device)
        self.tx = torch.as_tensor(sweep.tx, device=device, dtype=torch.float32)
        rx = torch.as_tensor(sweep.rx, device=device, dtype=torch.float32)
        self.antenna_position_sum = self.tx.unsqueeze(2) + rx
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
        self.elevation_block = grid.get("elevation_block_bins", 16)
        slope = radar["slope_hz_s"]
        sample_rate = radar["sample_rate_hz"]
        self.samples = radar["adc_samples"]
        adc_time = torch.arange(self.samples, device=device, dtype=torch.float32) / sample_rate
        frequency = radar["start_hz"] + slope * (radar["adc_start_s"] + adc_time)
        self.wavenumber = (2 * math.pi / C) * frequency
        self.range_phase = (4 * math.pi * slope / C) * adc_time
        self.range_to_bin = 2 * slope / (C * sample_rate)
        channel_phase = torch.deg2rad(torch.as_tensor(radar["channel_phase_deg"], device=device, dtype=torch.float32))
        calibration = torch.polar(torch.ones_like(channel_phase), -channel_phase).reshape(*rx.shape[1:3], 1)
        window = torch.hann_window(self.samples, periodic=False, device=device)
        self.channel_window = calibration * (window / window.sum())
        self.apertures = self._find_apertures(sweep, math.radians(grid["beam_half_width_deg"]))

    def prepare(self, echo):
        return echo * self.channel_window

    def _find_apertures(self, sweep, limit):
        midpoint = sweep.interval[0] + (sweep.interval[1] - sweep.interval[0]) // 2
        chirp_times = sweep.chirp_times.reshape(sweep.orbit_azimuth.shape)
        middle, tx = np.unravel_index(np.abs(chirp_times - midpoint).argmin(), chirp_times.shape)
        orbit = torch.as_tensor(sweep.orbit_azimuth, device=self.azimuth.device, dtype=self.azimuth.dtype)
        turn = 2 * math.pi
        # Lift each output bearing into the selected revolution before using the adjacent chirps.
        centres = self.azimuth + turn * ((orbit[middle, tx] - self.azimuth) / turn).round()
        offset = (orbit - centres[:, None, None]).abs() / limit
        within_aperture = offset < 1
        taper = torch.cos((math.pi / 2) * offset.clamp(max=1)).square() * within_aperture
        azimuth_rows, frame_rows = torch.where(within_aperture.any(dim=-1))
        counts = torch.bincount(azimuth_rows, minlength=len(self.azimuth)).tolist()
        return list(zip(frame_rows.split(counts), taper[azimuth_rows, frame_rows].split(counts)))

    def rays(self, azimuth, elevations):
        angle = self.azimuth[azimuth]
        cos = elevations.cos()
        return torch.stack((angle.sin() * cos, angle.cos() * cos, elevations.sin()), dim=-1)

    def image(self, echo, azimuths, elevations=None, ranges=None):
        elevations = self.elevation if elevations is None else elevations
        ranges = self.ranges if ranges is None else ranges
        bins = ranges * (self.range_to_bin * self.fft_size)
        lower = bins.floor().long()
        fraction = bins - lower
        images = []
        for azimuth in azimuths:
            frames, taper = self.apertures[azimuth]
            if not len(frames):
                images.append(echo.real.new_zeros((len(elevations), len(ranges))))
                continue
            signals = (echo[frames] * taper[..., None, None]).flatten(0, 2)
            weight = (taper.sum() * echo.shape[2]).clamp_min(EPS)
            positions = self.antenna_position_sum[frames].reshape(-1, 3)
            directions = self.rays(azimuth, elevations)
            blocks = []
            for rays in directions.split(self.elevation_block):
                # Steer each fast-time sample with the wavelength at which it was acquired.
                phase = (rays @ positions.T).unsqueeze(-1) * self.wavenumber
                steering = torch.polar(torch.ones_like(phase), phase)
                beam = (steering * signals).sum(dim=1) / weight
                amplitude = torch.fft.fft(beam, n=self.fft_size).abs()
                blocks.append(torch.lerp(amplitude[:, lower], amplitude[:, lower + 1], fraction))
            images.append(torch.cat(blocks, dim=0))
        return torch.stack(images)

    def scattering(self, echo, settings):
        return extract_scattering(self, echo, settings)


def radar_grid(imager, sweep):
    return {
        "azimuth_rad": imager.azimuth.cpu().numpy(),
        "elevation_rad": imager.elevation.cpu().numpy(),
        "range_m": imager.ranges.cpu().numpy(),
        "origin_world_m": sweep.origin_world,
        "rotation_world_from_grid": sweep.rotation_world,
        "sweep_interval_ns": sweep.interval,
    }
