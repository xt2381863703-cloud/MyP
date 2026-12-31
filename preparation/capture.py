from dataclasses import dataclass
from functools import cached_property

import numpy as np
import yaml

from .geometry import PoseTrack, axis_rotation, quaternion_matrix, read_columns, timestamp_ns, yaw_matrix


C = 299_792_458.0


def read_config(path):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    sections = ("radar", "imaging", "material", "training")
    if not isinstance(config, dict) or set(config) != set(sections):
        raise ValueError(f"{path} 须使用 {sections} 四个配置段")
    for section in sections:
        if not isinstance(config.get(section), dict):
            raise ValueError(f"{path} 缺少 {section} 配置")
    radar, grid, material, training = (config[key] for key in sections)
    ntx, nrx = len(radar["tx_order"]), len(radar["rx_channels"])
    if (
        ntx != len(radar["tx_z_m"]) or nrx != len(radar["rx_z_m"])
        or ntx * nrx != len(radar["channel_phase_deg"]) or ntx * nrx == 0
        or radar["iq_layout"] not in {"qqii", "iiqq", "qiqi", "iqiq"}
        or radar["motor_sign"] not in {-1, 1}
        or radar["adc_samples"] < 4 or radar["adc_samples"] % 2
    ):
        raise ValueError("雷达的阵元、采样或 I/Q 配置不一致")
    for key in ("start_hz", "slope_hz_s", "sample_rate_hz", "chirp_period_s", "max_pose_gap_s", "max_motor_gap_s"):
        if not np.isfinite(radar[key]) or radar[key] <= 0:
            raise ValueError(f"radar.{key} 必须为正数")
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
    echo: np.ndarray
    tx: np.ndarray
    rx: np.ndarray
    heading: np.ndarray
    origin_world: np.ndarray
    rotation_world: np.ndarray


class RadarRecording:
    def __init__(self, directory, config):
        self.radar, self.grid = config["radar"], config["imaging"]
        self.frame_indices, self.times = read_columns(
            directory / "radar_time.txt", ("frame_index", "timestamp"), (int, timestamp_ns)
        )
        if np.any(np.diff(self.frame_indices) <= 0) or np.any(np.diff(self.times) <= 0):
            raise ValueError(f"{directory} 的雷达帧号和时间必须严格递增")
        self.ntx, self.nrx = len(self.radar["tx_order"]), len(self.radar["rx_channels"])
        words = 2 * self.ntx * self.nrx * self.radar["adc_samples"]
        raw = sorted(directory.glob("adc_data_Raw_*.bin"))
        if len(raw) != 1 or raw[0].stat().st_size != 2 * words * len(self.times):
            raise ValueError(f"{directory} 需要一个与雷达时间戳、阵元、采样数匹配的 ADC 文件")
        self.adc = np.memmap(raw[0], mode="r", dtype="<i2", shape=(len(self.times), words))
        self.motor_times, angles = read_columns(directory / "motor.txt", ("timestamp", "degree"), (timestamp_ns, float))
        if np.any(np.diff(self.motor_times) <= 0) or not np.isfinite(angles).all():
            raise ValueError(f"{directory} 的电机角度必须有限且时间严格递增")
        self.motor_angles = np.rad2deg(np.unwrap(np.deg2rad(angles)))
        self.direction = np.sign(self.motor_angles[-1] - self.motor_angles[0])
        if self.direction == 0 or np.any(self.direction * np.diff(self.motor_angles) < -0.1):
            raise ValueError("电机记录须包含连续同向的旋转")
        self.motor_progress = np.maximum.accumulate(
            self.direction * (self.motor_angles - self.radar["motor_home_deg"])
        )
        sample_middle_s = (self.radar["adc_samples"] - 1) / (2 * self.radar["sample_rate_hz"])
        self.tx_delay = np.rint(1e9 * (
            sample_middle_s + np.arange(self.ntx) * self.radar["chirp_period_s"]
        )).astype(np.int64)
        self.motor_offset = round(self.radar["motor_time_offset_s"] * 1e9)
        self.motor_axis = np.asarray(self.radar.get("axis_unit_body", [0, 0, 1]), dtype=np.float64)
        if self.motor_axis.shape != (3,) or not np.isfinite(self.motor_axis).all() or np.linalg.norm(self.motor_axis) < 1e-8:
            raise ValueError("radar.axis_unit_body 须为有限的非零三维转轴")
        if "home_orientation_xyzw" in self.radar:
            home = np.asarray(self.radar["home_orientation_xyzw"], dtype=np.float64)
            if home.shape != (4,):
                raise ValueError("radar.home_orientation_xyzw 须为四元数")
            self.home_orientation = quaternion_matrix(home)
        else:
            self.home_orientation = yaw_matrix(np.asarray(np.deg2rad(self.radar["home_heading_deg"])))

    def covered_frames(self, start, end):
        return (
            max(self.times[0], self.motor_times[0] - self.motor_offset, start),
            min(self.times[-1], self.motor_times[-1] - self.motor_offset, end) - self.tx_delay[-1],
        )

    def full_turns(self, frame_start, frame_end):
        if frame_end <= frame_start:
            raise ValueError("雷达、电机与运动传感器的记录时间没有交集")
        motor_origin = self.motor_times[0]
        bounds = np.interp(
            np.array([frame_start, frame_end]) + self.motor_offset - motor_origin,
            self.motor_times - motor_origin, self.motor_progress,
        )
        start_turn, end_turn = int(np.ceil(bounds[0] / 360)), int(np.floor(bounds[1] / 360))
        edges = np.interp(
            360 * np.arange(start_turn, end_turn + 1), self.motor_progress, self.motor_times - motor_origin
        ).round().astype(np.int64) + motor_origin - self.motor_offset
        if len(edges) < 2:
            raise ValueError("雷达、电机与运动传感器没有共同覆盖的完整转圈")
        return np.column_stack((edges[:-1], edges[1:]))

    def unpack(self, adc_words):
        pairs = adc_words.reshape(len(adc_words), self.ntx, self.nrx, -1, 4).astype(np.float32)
        layout = self.radar["iq_layout"]
        real = pairs[..., [i for i, part in enumerate(layout) if part == "i"]]
        imag = pairs[..., [i for i, part in enumerate(layout) if part == "q"]]
        return ((real + 1j * imag) / 32768).reshape(len(adc_words), self.ntx, self.nrx, self.radar["adc_samples"])

    @cached_property
    def sensor_background(self):
        # Returns fixed in the sensor frame remain phase-aligned across full rotations.
        start, end = self.covered_frames(self.times[0], self.times[-1])
        turns = self.full_turns(start, end)
        first, last = np.searchsorted(self.times, [turns[0, 0], turns[-1, 1]])
        if last - first < 2:
            raise ValueError("完整转圈内没有足够的 ADC 帧用于估计雷达固定杂波")
        mean_words = self.adc[first:last].mean(axis=0, keepdims=True, dtype=np.float64)
        return self.unpack(mean_words)[0]

    def decode(self, rows):
        return self.unpack(self.adc[rows]) - self.sensor_background

    def motor_at(self, times, correction_deg=0.0):
        motor_query = times + self.motor_offset
        right = np.searchsorted(self.motor_times, motor_query, side="right").clip(1, len(self.motor_times) - 1)
        if np.any(
            (motor_query < self.motor_times[0]) | (motor_query > self.motor_times[-1])
            | (self.motor_times[right] - self.motor_times[right - 1] > round(self.radar["max_motor_gap_s"] * 1e9))
        ):
            raise ValueError("电机角度记录未覆盖请求时间，或间隙超过配置上限")
        degrees = np.interp(motor_query - self.motor_times[0], self.motor_times - self.motor_times[0], self.motor_angles)
        physical = degrees - self.radar["motor_home_deg"] + correction_deg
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
        self.frame_start, self.frame_end = self.covered_frames(
            self.poses.times[0] - self.pose_offset, self.poses.times[-1] - self.pose_offset,
        )
        self.intervals = self.full_turns(self.frame_start, self.frame_end)

    def sweep(self, index, motor_angle_correction_deg=0.0):
        if not 0 <= index < len(self.intervals):
            raise ValueError(f"转圈索引 {index} 越界，可用索引 0–{len(self.intervals) - 1}")
        interval = self.intervals[index]
        margin = round((interval[1] - interval[0]) * self.grid["beam_half_width_deg"] / 240)
        lo = np.searchsorted(self.times, max(interval[0] - margin, self.frame_start))
        hi = np.searchsorted(self.times, min(interval[1] + margin, self.frame_end), side="right")
        stride = self.grid["frame_stride"]
        rows = np.arange(lo + (-lo % stride), hi, stride)
        if len(rows) < 2:
            raise ValueError("该转圈内没有足够的 ADC 帧")
        times = self.times[rows, None] + self.tx_delay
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
        return Sweep(self.frame_indices[rows], self.times[rows], interval, self.decode(rows), tx, rx, heading, origin, mid_rotation)
