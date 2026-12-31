from dataclasses import dataclass
from functools import cached_property

import numpy as np
import yaml

from data_init.radar import PreparedRadarTimeline

from ..pose.geometry import PoseTrack, axis_rotation, quaternion_matrix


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
    for key in ("start_hz", "slope_hz_s", "sample_rate_hz", "max_pose_gap_s"):
        if not np.isfinite(radar[key]) or radar[key] <= 0:
            raise ValueError(f"radar.{key} 必须为正数")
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
        self.timeline = PreparedRadarTimeline(directory)
        waveform = self.timeline.parameters
        motor = self.timeline.report["motor"]
        if (
            any(self.radar[key] != waveform[key] for key in ("tx_order", "rx_channels", "adc_samples"))
            or not all(np.isclose(self.radar[key], waveform[key], rtol=1e-9, atol=0)
                       for key in ("start_hz", "slope_hz_s", "sample_rate_hz", "adc_start_s"))
            or not np.isclose(motor["frame_angle_home_motor_deg"], self.radar["motor_home_deg"])
            or motor["frame_angle_motor_to_rh_sign"] != self.radar["motor_sign"]
        ):
            raise ValueError(f"{directory} 的波形、阵列或 HOME 标定与 preparation 配置不匹配")
        self.frame_indices, self.times = self.timeline.frame_indices, self.timeline.mids
        self.ntx, self.nrx = len(self.radar["tx_order"]), len(self.radar["rx_channels"])
        self.shape = (self.timeline.loops, self.ntx, self.nrx, self.radar["adc_samples"])
        self.adc = np.memmap(
            self.timeline.binary, mode="r", dtype="<i2", shape=(len(self.times), self.timeline.frame_bytes // 2),
        )
        self.motor_axis = np.asarray(self.radar["axis_unit_body"], dtype=np.float64)
        if self.motor_axis.shape != (3,) or not np.isfinite(self.motor_axis).all() or np.linalg.norm(self.motor_axis) < 1e-8:
            raise ValueError("radar.axis_unit_body 须为有限的非零三维转轴")
        home = np.asarray(self.radar["home_orientation_xyzw"], dtype=np.float64)
        if home.shape != (4,):
            raise ValueError("radar.home_orientation_xyzw 须为四元数")
        self.home_orientation = quaternion_matrix(home)

    def covered_sweeps(self, start, end):
        intervals = self.timeline.intervals
        ids = np.flatnonzero((intervals[:, 0] >= start) & (intervals[:, 1] <= end))
        if not len(ids):
            raise ValueError("雷达、电机与运动传感器没有共同覆盖的完整转圈")
        return ids

    def unpack(self, adc_words):
        samples = self.radar["adc_samples"]
        pairs = adc_words.reshape(len(adc_words), *self.shape[:-1], samples // 2, 4).astype(np.float32)
        layout = self.radar["iq_layout"]
        real = pairs[..., [i for i, part in enumerate(layout) if part == "i"]]
        imag = pairs[..., [i for i, part in enumerate(layout) if part == "q"]]
        return ((real + 1j * imag) / 32768).reshape(len(adc_words), *self.shape)

    @cached_property
    def sensor_background(self):
        total = np.zeros(self.adc.shape[1], dtype=np.float64)
        for index in range(0, len(self.adc), 1024):
            total += self.adc[index:index + 1024].sum(axis=0, dtype=np.float64)
        return self.unpack((total / len(self.adc))[None, :])[0]

    def decode(self, rows):
        return self.unpack(self.adc[rows]) - self.sensor_background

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
