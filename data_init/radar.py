import csv
import json
from dataclasses import dataclass

import numpy as np
import yaml


RADAR_NAME = "preparation_data.bin"
DEFAULT_MOTOR_GAP_NS = 150_000_000
FRAME_TIMES = ("frame_index", "adc_start_ns", "adc_mid_ns", "adc_end_ns", "clock_segment")


class RadarFrames:
    def __init__(self, directory, binary, metadata):
        self.binary = binary
        config_path = directory / "radar_config.yaml"
        self.waveform = yaml.safe_load(config_path.read_text(encoding="utf-8"))["radar"]
        waveform = self.waveform
        self.loops = waveform["numloops_per_frame"]
        self.chirp_period_s = (waveform["idle_time_us"] + waveform["ramp_end_time_us"]) * 1e-6
        self.parameters = {
            "tx_order": waveform["tx_order"], "rx_channels": waveform["rx_channels"],
            "adc_samples": waveform["adc_samples"], "start_hz": waveform["start_freq_ghz"] * 1e9,
            "slope_hz_s": waveform["freq_slope_mhz_us"] * 1e12,
            "sample_rate_hz": waveform["sample_rate_ksps"] * 1e3,
            "adc_start_s": waveform["adc_start_time_us"] * 1e-6,
        }
        ntx, nrx = len(waveform["tx_order"]), len(waveform["rx_channels"])
        samples, sample_rate = self.parameters["adc_samples"], self.parameters["sample_rate_hz"]
        if (
            type(self.loops) is not int or self.loops < 1 or min(ntx, nrx) < 1
            or type(samples) is not int or samples < 1 or waveform["chirps_per_loop"] != ntx
            or not np.isfinite(sample_rate) or sample_rate <= 0
            or not np.isfinite(self.chirp_period_s) or self.chirp_period_s <= 0
        ):
            raise ValueError(f"{config_path} 的雷达波形或阵列无效")

        self.frame_bytes = 4 * self.loops * ntx * nrx * samples
        if metadata["frame_bytes"] != self.frame_bytes:
            raise ValueError(f"{directory} 的 ADC 帧长与波形不匹配")
        path = directory / "radar_frames.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            frames = list(csv.DictReader(stream))
        if len(frames) < 2 or len(frames) * self.frame_bytes != binary.stat().st_size:
            raise ValueError(f"{path} 的帧数与 ADC 文件大小不匹配")
        self.frame_indices, self.starts, self.mids, self.ends, self.segments = np.asarray([
            [int(row[key]) for key in FRAME_TIMES] for row in frames
        ], dtype=np.int64).T
        if (
            self.frame_indices[0] < 0 or self.starts[0] <= 0
            or np.any(np.diff(self.frame_indices) <= 0) or np.any(np.diff(self.segments) < 0)
            or np.any(self.starts >= self.mids) or np.any(self.mids >= self.ends)
            or np.any(self.ends[:-1] >= self.starts[1:])
        ):
            raise ValueError(f"{path} 的帧序或 ADC 时间窗无效")

        report_path = directory / "rotation_clock_report.json"
        self.report = json.loads(report_path.read_text(encoding="utf-8"))
        motor = self.report["motor"]
        if (
            self.report["radar"]["clock"] != "CLOCK_REALTIME" or motor["clock"] != "CLOCK_REALTIME"
            or self.report["serial_clock"]["host_clock_step_detected"]
            or not np.isfinite(motor["frame_angle_home_motor_deg"])
            or motor["frame_angle_motor_to_rh_sign"] not in {-1, 1}
        ):
            raise ValueError(f"{report_path} 的时钟或 HOME 标定无效")
        self.angle_reference = motor["frame_angle_reference"]
        self.timed = np.array([
            row["status"] == "estimated" and row["angle_status"] == "estimated"
            and row["angle_reference"] == self.angle_reference for row in frames
        ])
        self.complete = np.array([row["complete"] == "1" for row in frames])
        self.frame_angles = np.asarray([
            [float(row[key]) if good else np.nan for key in (
                "angle_adc_start_deg", "angle_adc_mid_deg", "angle_adc_end_deg",
            )]
            for row, good in zip(frames, self.timed)
        ])
        self.timed &= np.isfinite(self.frame_angles).all(axis=1)

        chirps = self.loops * ntx
        adc_span_s = samples / sample_rate
        sample_middle_s = (samples - 1) / (2 * sample_rate)
        fractions = (np.arange(chirps) * self.chirp_period_s + sample_middle_s) / (
            (chirps - 1) * self.chirp_period_s + adc_span_s
        )
        self.chirp_times = (
            self.starts[:, None] + np.rint((self.ends - self.starts)[:, None] * fractions).astype(np.int64)
        ).reshape(-1, self.loops, ntx)


@dataclass
class MotorTrack:
    times: np.ndarray
    angles: np.ndarray
    segments: np.ndarray
    offset_ns: int
    max_gap_ns: int

    def __post_init__(self):
        if (
            len(self.times) < 2 or np.any(np.diff(self.times) <= 0)
            or not np.isfinite(self.angles).all() or np.any(np.diff(self.segments) < 0)
            or self.max_gap_ns <= 0
        ):
            raise ValueError("电机角度时间轨迹或最大采样间隙无效")

    def covers(self, times):
        query = times + self.offset_ns
        right = np.searchsorted(self.times, query, side="right").clip(1, len(self.times) - 1)
        left = right - 1
        return (
            (query >= self.times[left]) & (query <= self.times[right])
            & (self.times[right] - self.times[left] <= self.max_gap_ns)
            & (self.segments[left] == self.segments[right])
        )

    def angles_at(self, times):
        if not np.all(self.covers(times)):
            raise ValueError("电机角度未覆盖请求时间，或时钟段和采样间隙不连续")
        origin = self.times[0]
        return np.interp(times + self.offset_ns - origin, self.times - origin, self.angles)


class PreparedRadarTimeline(RadarFrames):
    def __init__(self, directory):
        if not (directory / RADAR_NAME).is_file() and (directory / "data_init").is_dir():
            directory = directory / "data_init"
        binary = directory / RADAR_NAME
        metadata_path = directory / "adc_data.json"
        if not binary.is_file() or not metadata_path.is_file():
            raise ValueError(f"{directory} 缺少裁剪后的雷达产物，请先运行 /usr/bin/python3 -m data_init")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("radar_bin") != RADAR_NAME or "sweep_intervals_ns" not in metadata:
            raise ValueError(f"{metadata_path} 缺少 data_init 写入的 BIN 或转圈索引")
        super().__init__(directory, binary, metadata)

        self.intervals = np.asarray(metadata["sweep_intervals_ns"], dtype=np.int64)
        if (
            self.intervals.ndim != 2 or self.intervals.shape[1] != 2 or not len(self.intervals)
            or np.any(self.intervals[:, 0] >= self.intervals[:, 1])
            or np.any(self.intervals[:-1, 1] > self.intervals[1:, 0])
        ):
            raise ValueError(f"{metadata_path} 的 HOME 转圈区间无效")
        # Look up the exported interval for each row and require the full bundle to match.
        self.sweep_ids = np.searchsorted(self.intervals[:, 0], self.starts, side="right") - 1
        if (
            metadata["frames_written"] != len(self.frame_indices)
            or np.any(self.sweep_ids < 0) or np.any(self.ends >= self.intervals[self.sweep_ids, 1])
            or np.any(np.bincount(self.sweep_ids, minlength=len(self.intervals)) < 2)
            or not np.all(self.timed & self.complete)
        ):
            raise ValueError(f"{directory} 的雷达帧与已导出的完整转圈不匹配")

        path = directory / "motor_angles.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            angles = list(csv.DictReader(stream))
        self.motor = MotorTrack(
            np.array([int(row["timestamp_ns"]) for row in angles], dtype=np.int64),
            np.array([float(row["angle_home_deg"]) for row in angles]),
            np.array([int(row["clock_segment"]) for row in angles], dtype=np.int64),
            metadata["motor_time_offset_ns"], metadata.get("max_motor_gap_ns", DEFAULT_MOTOR_GAP_NS),
        )

    def rows_between(self, start, end):
        first = np.searchsorted(self.starts, start)
        last = np.searchsorted(self.ends, end)
        return np.arange(first, last)
