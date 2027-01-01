from dataclasses import dataclass
from pathlib import Path

import numpy as np

from data_init.radar import RADAR_NAME, PreparedRadarTimeline
from data_init.radar_hardware import unpack_adc
from data_init.sweeps import RawRadarTimeline
from preparation.io.output import new_output
from preparation.radar.capture import C


SWEEPS_PER_CAPTURE = 3
AZIMUTH_BINS = 360
DISPLAY_FLOOR_DB = -50


@dataclass(frozen=True)
class SweepHeatmap:
    index: int
    frames: int
    power: np.ndarray


@dataclass(frozen=True)
class CaptureHeatmaps:
    directory: Path
    range_edges_m: np.ndarray
    sweeps: list[SweepHeatmap]


def read_heatmaps(directory, config, rotation, rng):
    radar, grid = config["radar"], config["imaging"]
    if (directory / RADAR_NAME).is_file():
        timeline = PreparedRadarTimeline(directory, radar)
    else:
        timeline = RawRadarTimeline(directory, rotation, radar)

    waveform = timeline.parameters
    if not isinstance(grid, dict) or set(grid) != {"range_min_m", "range_max_m", "fft_size"}:
        raise ValueError("imaging 必须且只能包含 range_min_m、range_max_m、fft_size")
    samples, fft_size = waveform["adc_samples"], grid["fft_size"]
    max_range = C * waveform["sample_rate_hz"] / (4 * waveform["slope_hz_s"])
    if not 0 < grid["range_min_m"] < grid["range_max_m"] < max_range:
        raise ValueError(f"imaging 的距离范围须位于 (0, {max_range:.3f}) m 内")
    if type(fft_size) is not int or fft_size < samples:
        raise ValueError(f"imaging.fft_size 必须是不小于 {samples} 的整数")

    rows = np.flatnonzero(timeline.sweep_ids >= 0)
    sweep_ids = timeline.sweep_ids[rows]
    candidates = []
    for sweep_rows in np.split(rows, np.flatnonzero(np.diff(sweep_ids)) + 1):
        if not len(sweep_rows):
            continue
        chirp_times = timeline.chirp_times[sweep_rows]
        if not timeline.motor.covers(chirp_times).all():
            continue
        angle = -radar["motor_sign"] * timeline.motor.angles_at(chirp_times)
        bins = np.floor(np.mod(angle, 360)).astype(np.intp).ravel() % AZIMUTH_BINS
        counts = np.bincount(bins, minlength=AZIMUTH_BINS)
        if np.all(counts):
            candidates.append((sweep_rows, bins, counts))
    if len(candidates) < SWEEPS_PER_CAPTURE:
        raise ValueError(f"{directory} 只有 {len(candidates)} 圈覆盖全部方位，需要 {SWEEPS_PER_CAPTURE} 圈")

    range_step = C * waveform["sample_rate_hz"] / (2 * waveform["slope_hz_s"] * fft_size)
    ranges = np.arange(fft_size // 2 + 1) * range_step
    range_bins = np.flatnonzero((ranges >= grid["range_min_m"]) & (ranges <= grid["range_max_m"]))
    if not len(range_bins):
        raise ValueError("配置的距离范围内没有 FFT 采样点")
    selected_ranges = ranges[range_bins]
    range_edges = np.r_[selected_ranges - range_step / 2, selected_ranges[-1] + range_step / 2]

    adc_words = np.memmap(
        timeline.binary, mode="r", dtype="<i2", shape=(len(timeline.frame_indices), timeline.frame_bytes // 2),
    )
    adc_shape = (timeline.loops, len(waveform["tx_order"]), len(waveform["rx_channels"]), samples)
    window = np.hanning(samples)
    window_sum = window.sum()

    sweeps = []
    for choice in sorted(rng.choice(len(candidates), SWEEPS_PER_CAPTURE, replace=False)):
        sweep_rows, bins, counts = candidates[choice]
        index = int(timeline.sweep_ids[sweep_rows[0]])
        adc = unpack_adc(adc_words[sweep_rows], adc_shape, radar)
        spectrum = np.fft.fft((adc - adc.mean(axis=-1, keepdims=True)) * window, n=fft_size, axis=-1)
        chirp_power = (np.abs(spectrum[..., range_bins] / window_sum) ** 2).mean(axis=-2)
        power = np.zeros((AZIMUTH_BINS, len(range_bins)))
        np.add.at(power, bins, chirp_power.reshape(-1, len(range_bins)))
        power /= counts[:, None]
        if not np.isfinite(power).all() or not np.any(power > 0):
            raise ValueError(f"{directory} 的圈索引 {index} 没有有效回波功率")
        sweeps.append(SweepHeatmap(index, len(sweep_rows), power))
    return CaptureHeatmaps(directory, range_edges, sweeps)


def write_heatmaps(output, groups, grid):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    peak = max(sweep.power.max() for group in groups for sweep in group.sweeps)
    angle_edges = np.arange(AZIMUTH_BINS + 1)
    figure = Figure(figsize=(12.8, 1.2 + 3.8 * len(groups)), layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle("Radar range–azimuth heatmaps")
    figure.supxlabel("Azimuth from motor HOME (° clockwise)")
    figure.supylabel("Range (m)")
    layout = figure.add_gridspec(len(groups), SWEEPS_PER_CAPTURE + 1, width_ratios=(1, 1, 1, 0.06))
    for row, group in enumerate(groups):
        capture = group.directory.parent if group.directory.name == "data_init" else group.directory
        for column, sweep in enumerate(group.sweeps):
            axis = figure.add_subplot(layout[row, column])
            level_db = 10 * np.log10(np.maximum(sweep.power / peak, np.finfo(float).tiny))
            mesh = axis.pcolormesh(
                angle_edges, group.range_edges_m, level_db.T, shading="flat",
                cmap="magma", vmin=DISPLAY_FLOOR_DB, vmax=0,
            )
            axis.set(
                xlim=(0, 360), ylim=(grid["range_min_m"], grid["range_max_m"]),
                xticks=np.arange(0, 361, 60),
            )
            title = f"Sweep {sweep.index} · {sweep.frames:,} frames"
            axis.set_title(f"{capture.name}\n{title}", fontsize=10)
    scale_axis = figure.add_subplot(layout[:, -1])
    figure.colorbar(mesh, cax=scale_axis, extend="min", label="Echo power relative to shared peak (dB)")
    with new_output(output) as stream:
        figure.savefig(stream, format="png", dpi=160)
