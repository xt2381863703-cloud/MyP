from dataclasses import dataclass

import numpy as np
import yaml

from data_init.radar import PreparedRadarTimeline
from data_init.radar_hardware import read_hardware_config, unpack_adc

from ..pose.geometry import PoseTrack, axis_rotation, quaternion_matrix


C = 299_792_458.0


def read_config(path):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    sections = ("radar", "imaging", "material", "training")
    if not isinstance(config, dict) or set(config) - {"pose_estimation"} != set(sections):
        raise ValueError(f"{path} 须包含 {sections} 四个配置段，可选 pose_estimation")
    if "pose_estimation" in config and not isinstance(config["pose_estimation"], dict):
        raise ValueError(f"{path} 的 pose_estimation 须为映射")
    for section in sections:
        if not isinstance(config.get(section), dict):
            raise ValueError(f"{path} 缺少 {section} 配置")
    settings, grid, material, training = (config[key] for key in sections)
    hardware = read_hardware_config()
    channels = len(hardware["tx_order"]) * len(hardware["rx_channels"])
    phase = np.asarray(settings.get("channel_phase_deg", np.zeros(channels)), dtype=np.float64)
    if phase.shape != (channels,) or not np.isfinite(phase).all():
        raise ValueError(f"radar.channel_phase_deg 须包含 {channels} 个有限相位值")
    radar = {
        **hardware, "channel_phase_deg": phase,
        "pose_time_offset_s": settings["pose_time_offset_s"], "max_pose_gap_s": settings["max_pose_gap_s"],
    }
    config["radar"] = radar
    if not np.isfinite(radar["max_pose_gap_s"]) or radar["max_pose_gap_s"] <= 0:
        raise ValueError("radar.max_pose_gap_s 必须为正数")
    if not np.isfinite(radar["pose_time_offset_s"]):
        raise ValueError("radar.pose_time_offset_s 必须为有限值")
    max_range = C * radar["sample_rate_hz"] / (4 * radar["slope_hz_s"])
    if not (0 < grid["range_min_m"] < grid["range_max_m"] < max_range):
        raise ValueError(f"距离网格必须在正距离带宽内，当前最大距离为 {max_range:.3f} m")
    if not (0 < grid["range_step_m"] <= grid["range_max_m"] - grid["range_min_m"]):
        raise ValueError("range_step_m 超出距离网格范围")
    if not (0 < grid["beam_half_width_deg"] < 90 and 0 < grid["elevation_limit_deg"] < 90):
        raise ValueError("方位波束和俯仰半角必须小于 90 度")
    if grid["fft_size"] < radar["adc_samples"] or min(
        grid["azimuth_bins"], grid["elevation_bins"], grid["frame_stride"], grid["range_block_bins"],
        *[material[key] for key in ("azimuth_stride", "elevation_stride", "range_stride", "peaks_per_ray")],
        training["azimuths_per_step"],
    ) < 1 or grid["azimuth_bins"] < 2 or grid["elevation_bins"] < 2:
        raise ValueError("网格、FFT 和抽样参数无效")
    if not (0 <= material["min_coherence"] <= 1 and 0 < material["min_view_span_deg"] <= 180):
        raise ValueError("散射特征的相干度或视角覆盖阈值无效")
    if (
        min(material["min_peak_to_background"], training["min_peak_to_background"]) < 1
        or not 0 <= training["min_peak_fraction"] <= 1 or training["echo_regularization"] < 0
    ):
        raise ValueError("峰背景比、有效回波阈值或回波正则参数无效")
    return config


@dataclass
class Sweep:
    frame_indices: np.ndarray
    times: np.ndarray
    interval: np.ndarray
    chirp_times: np.ndarray
    echo: np.ndarray
    tx: np.ndarray
    rx: np.ndarray
    heading: np.ndarray
    origin_world: np.ndarray
    rotation_world: np.ndarray


class RadarRecording:
    def __init__(self, directory, config):
        self.radar, self.grid = config["radar"], config["imaging"]
        self.timeline = PreparedRadarTimeline(directory, self.radar)
        self.frame_indices, self.times = self.timeline.frame_indices, self.timeline.mids
        self.ntx, self.nrx = len(self.radar["tx_order"]), len(self.radar["rx_channels"])
        self.shape = (self.timeline.loops, self.ntx, self.nrx, self.radar["adc_samples"])
        self.adc = np.memmap(
            self.timeline.binary, mode="r", dtype="<i2", shape=(len(self.times), self.timeline.frame_bytes // 2),
        )
        self._sweep_backgrounds = {}
        self.motor_axis = np.asarray(self.radar["axis_unit_body"], dtype=np.float64)
        home = np.asarray(self.radar["home_orientation_xyzw"], dtype=np.float64)
        self.home_orientation = quaternion_matrix(home)

    def covered_sweeps(self, start, end):
        intervals = self.timeline.intervals
        ids = np.flatnonzero((intervals[:, 0] >= start) & (intervals[:, 1] <= end))
        if not len(ids):
            raise ValueError("雷达、电机与运动传感器没有共同覆盖的完整转圈")
        return ids

    def unpack(self, adc_words):
        # Keep the common phase convention of existing complex ADC outputs.
        return 1j * unpack_adc(adc_words, self.shape, self.radar)

    def _sweep_background(self, sweep_id):
        background = self._sweep_backgrounds.get(sweep_id)
        if background is None:
            first, end = np.searchsorted(self.timeline.sweep_ids, [sweep_id, sweep_id + 1])
            mean_words = self.adc[first:end].mean(axis=0, dtype=np.float64, keepdims=True)
            background = self.unpack(mean_words)[0]
            self._sweep_backgrounds[sweep_id] = background
        return background

    def decode(self, rows):
        echo = self.unpack(self.adc[rows])
        sweep_ids = self.timeline.sweep_ids[rows]
        for sweep_id in np.unique(sweep_ids):
            echo[sweep_ids == sweep_id] -= self._sweep_background(sweep_id)
        return echo

    def motor_at(self, times, correction_deg=0.0):
        physical = self.timeline.motor.angles_at(times) + correction_deg
        return axis_rotation(np.deg2rad(self.radar["motor_sign"] * physical), self.motor_axis)

    def antenna_body(self, times, correction_deg=0.0):
        motor = self.motor_at(times, correction_deg)
        axis = np.asarray(self.radar["axis_body_m"])
        centre = axis + motor @ np.asarray(self.radar["home_offset_m"])
        mount = motor @ self.home_orientation
        return centre, mount


class Capture(RadarRecording):
    def __init__(self, directory, pose_file, config):
        super().__init__(directory, config)
        self.poses = PoseTrack.read(pose_file, self.radar["max_pose_gap_s"])
        self.pose_offset = round(self.radar["pose_time_offset_s"] * 1e9)
        self.frame_start = self.poses.times[0] - self.pose_offset
        self.frame_end = self.poses.times[-1] - self.pose_offset
        self.sweep_ids = self.covered_sweeps(self.frame_start, self.frame_end)
        self.intervals = self.timeline.intervals[self.sweep_ids]

    def sweep(self, index, motor_angle_correction_deg=0.0):
        if index not in self.sweep_ids:
            raise ValueError(f"转圈 {index} 无位姿覆盖，请用 sweeps 查看可用索引")
        interval = self.timeline.intervals[index]
        margin = round((interval[1] - interval[0]) * self.grid["beam_half_width_deg"] / 240)
        rows = self.timeline.rows_between(
            max(interval[0] - margin, self.frame_start), min(interval[1] + margin, self.frame_end),
        )
        rows = rows[self.frame_indices[rows] % self.grid["frame_stride"] == 0]
        chirp_times = self.timeline.chirp_times[rows]
        *_, covered = self.poses.brackets(chirp_times + self.pose_offset)
        if not np.all(covered[self.timeline.sweep_ids[rows] == index]):
            raise ValueError(f"位姿轨迹在转圈 {index} 内有间断")
        covered = covered.all(axis=(1, 2))
        rows, chirp_times = rows[covered], chirp_times[covered]
        if np.count_nonzero(self.timeline.sweep_ids[rows] == index) < 2:
            raise ValueError("该转圈内没有足够的 ADC 帧")
        times = chirp_times.reshape(-1, self.ntx)
        antenna, mount = self.antenna_body(times, motor_angle_correction_deg)
        position, body = self.poses.at(times + self.pose_offset)
        middle = interval[0] + (interval[1] - interval[0]) // 2
        mid_position, mid_rotation = self.poses.at(middle + self.pose_offset)
        axis = np.asarray(self.radar["axis_body_m"])
        origin = mid_position + mid_rotation @ axis
        centre = (position + (body @ antenna[..., None])[..., 0] - origin) @ mid_rotation
        heading = body @ mount
        up = heading[..., :, 2] @ mid_rotation
        heading = heading[..., :, 1] @ mid_rotation
        tx = centre + up * np.asarray(self.radar["tx_z_m"])[None, :, None]
        rx = centre[:, :, None, :] + up[:, :, None, :] * np.asarray(self.radar["rx_z_m"])[None, None, :, None]
        echo = self.decode(rows).reshape(-1, *self.shape[1:])
        return Sweep(self.frame_indices[rows], self.times[rows], interval, chirp_times, echo, tx, rx, heading, origin, mid_rotation)


def signature(capture):
    return {
        **{key: capture.radar[key] for key in (
            "tx_order", "rx_channels", "adc_samples", "start_hz", "slope_hz_s", "sample_rate_hz", "adc_start_s",
        )},
        "loops": capture.timeline.loops, "chirp_period_s": capture.timeline.chirp_period_s,
    }
