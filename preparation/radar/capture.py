from dataclasses import dataclass

import numpy as np

from data_init.paths import read_yaml_mapping
from data_init.radar import PreparedRadarTimeline
from data_init.radar_hardware import radar_processing_config, unpack_adc, validate_range_fft

from ..pose.geometry import PoseTrack, axis_rotation, quaternion_matrix


def read_config(path, data_settings):
    config = read_yaml_mapping(path)
    grid, material = config["imaging"], config["material"]
    if not isinstance(grid, dict) or not isinstance(material, dict):
        raise ValueError(f"{path} 的 imaging 和 material 须为映射")
    config["radar"] = radar = radar_processing_config(data_settings["radar"])
    validate_range_fft(grid, radar)
    if not (0 < grid["range_step_m"] <= grid["range_max_m"] - grid["range_min_m"]):
        raise ValueError("range_step_m 超出距离网格范围")
    if not (0 < grid["beam_half_width_deg"] < 90 and 0 < grid["elevation_limit_deg"] < 90):
        raise ValueError("方位波束和俯仰半角必须小于 90 度")
    counts = [grid[key] for key in ("azimuth_bins", "elevation_bins", "frame_stride", "range_block_bins")]
    counts += [material[key] for key in ("azimuth_stride", "elevation_stride", "range_stride", "peaks_per_ray")]
    if (
        any(type(value) is not int or value < 1 for value in counts)
        or min(grid["azimuth_bins"], grid["elevation_bins"]) < 2
    ):
        raise ValueError("网格、FFT 和抽样参数无效")
    if not (0 <= material["min_coherence"] <= 1 and 0 < material["min_view_span_deg"] <= 180):
        raise ValueError("散射特征的相干度或视角覆盖阈值无效")
    if not np.isfinite(material["min_peak_to_background"]) or material["min_peak_to_background"] < 1:
        raise ValueError("散射峰背景比须为至少 1 的有限值")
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
        self.shape = self.timeline.adc_shape
        self.ntx, self.nrx = self.shape[1:3]
        self.adc = self.timeline.open_adc()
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
        sweep_ids = self.covered_sweeps(self.frame_start, self.frame_end)
        intervals = self.timeline.intervals[sweep_ids] + self.pose_offset
        times = self.poses.times
        gaps = np.diff(times) > self.poses.max_gap_ns
        opened = np.searchsorted(times[:-1][gaps], intervals[:, 1], side="left")
        closed = np.searchsorted(times[1:][gaps], intervals[:, 0], side="right")
        self.sweep_ids = sweep_ids[opened == closed]
        if not len(self.sweep_ids):
            raise ValueError("位姿轨迹没有连续覆盖的完整转圈")
        self.intervals = self.timeline.intervals[self.sweep_ids]

    def sweep(self, index, motor_angle_correction_deg=0.0):
        if index not in self.sweep_ids:
            raise ValueError(f"转圈 {index} 无位姿覆盖，请将 preparation/config.yaml 的 task 设为 sweeps 查看索引")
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
