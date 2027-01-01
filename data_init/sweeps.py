import csv
import json
from dataclasses import dataclass

import numpy as np

from .radar import MotorTrack, RadarFrames


@dataclass(frozen=True)
class RotationSettings:
    turn_period_tolerance: float
    motor_time_offset_ns: int
    max_motor_gap_ns: int

    @classmethod
    def read(cls, config):
        tolerance, offset, gap = (
            config["turn_period_tolerance"], config["motor_time_offset_s"], config["max_motor_gap_s"],
        )
        if not 0 < tolerance < 0.5 or not np.isfinite(offset) or not np.isfinite(gap) or gap < 1e-9:
            raise ValueError("rotation 的周期容差、时间校正或最大采样间隙无效")
        return cls(tolerance, round(offset * 1e9), round(gap * 1e9))


class RawRadarTimeline(RadarFrames):
    def __init__(self, directory, settings, hardware=None):
        self.metadata = json.loads((directory / "adc_data.json").read_text(encoding="utf-8"))
        files = [path for path in directory.glob("adc_data_Raw_*.bin") if path.is_file()]
        if len(files) != 1:
            raise ValueError(f"{directory} 需要一个 adc_data_Raw_*.bin 文件")
        super().__init__(directory, files[0], self.metadata, hardware)
        if np.count_nonzero(self.timed) < 2:
            raise ValueError(f"{directory} 没有足够的已估算 ADC 时间与电机角度")
        self.motor = MotorTrack(
            np.column_stack((self.starts[self.timed], self.mids[self.timed], self.ends[self.timed])).reshape(-1),
            self.frame_angles[self.timed].reshape(-1),
            np.repeat(self.segments[self.timed], self.frame_angles.shape[1]),
            settings.motor_time_offset_ns, settings.max_motor_gap_ns,
        )

        runs = self.stable_index_runs(directory, self.metadata, self.report, settings.turn_period_tolerance)
        self.intervals = self.home_intervals(runs)
        indices = np.searchsorted(self.intervals[:, 0], self.starts, side="right") - 1
        contained = (indices >= 0) & (self.ends < self.intervals[indices, 1])
        valid = self.timed & self.complete & contained & self.motor.covers(self.chirp_times).all(axis=(1, 2))
        counts = np.bincount(indices[valid], minlength=len(self.intervals))
        if np.any(counts < 2):
            raise ValueError(f"{directory} 有完整转圈缺少可用的 ADC 帧")
        self.sweep_ids = np.where(valid, indices, -1)

    def stable_index_runs(self, directory, metadata, report, tolerance):
        path = directory / "esp_gpio_events.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            events = [row for row in csv.DictReader(stream) if row["status"] == "matched"]
        index = []
        stops = []
        for row in events:
            if row["kind"] == "I":
                kind, device_ms, steps, _, _, sequence = row["line"].split(",")
                if kind != "I" or int(sequence) != int(row["event_seq"]):
                    raise ValueError(f"{path} 的 I 事件序号不匹配")
                index.append((int(row["edge_realtime_ns"]), int(device_ms), int(steps), int(sequence)))
            elif row["kind"] == "RADAR_STOP":
                stops.append(int(row["edge_realtime_ns"]))
        if len(index) < 3 or len(stops) != 1:
            raise ValueError(f"{path} 缺少已配对的 I 或 S,RADAR_STOP 事件")
        times, device_ms, steps, sequences = np.asarray(index, dtype=np.int64).T
        if np.any(np.diff(times) <= 0) or np.any(np.diff(sequences) <= 0):
            raise ValueError(f"{path} 的 I 事件顺序无效")
        mapping = report["serial_clock"]["mapping_used_for_motor"]
        motor_start_us = metadata["hardware_trigger"]["motor_start"]["device_us"]
        motor_start_ns = mapping["reference_host_unix_ns"] + round(
            mapping["a"] * (motor_start_us - mapping["reference_device_us"]) * 1000
        )
        lower, upper = max(motor_start_ns, self.starts[0]), min(stops[0], self.ends[-1])
        periods = np.diff(times)
        device_period_ms = np.diff(device_ms) % (1 << 32)
        step_deltas = np.diff(steps)
        steps_per_turn = metadata["motor_steps_per_rev"]
        if not np.isfinite(steps_per_turn) or steps_per_turn <= 0:
            raise ValueError("ADC 采集元数据的 motor_steps_per_rev 必须为正数")
        direction = np.sign(np.median(step_deltas))
        single_turn = (
            (times[:-1] >= lower) & (times[1:] <= upper)
            & (np.abs(direction * step_deltas / steps_per_turn - 1) <= tolerance)
            & (device_period_ms > 0) & (np.abs(1e6 * device_period_ms / periods - 1) <= tolerance)
        )
        if not np.any(single_turn):
            raise ValueError(f"{path} 没有雷达覆盖的完整电机转圈")
        period = np.median(periods[single_turn])
        stable = np.flatnonzero(single_turn & (np.abs(periods / period - 1) <= tolerance))
        return [
            (times[run[0]], times[run[-1] + 1], int(direction))
            for run in np.split(stable, np.flatnonzero(np.diff(stable) > 1) + 1) if len(run)
        ]

    def home_intervals(self, runs):
        intervals = []
        for begin, end, direction in runs:
            lower, upper = max(begin + self.motor.offset_ns, self.motor.times[0]), min(
                end + self.motor.offset_ns, self.motor.times[-1],
            )
            if upper <= lower:
                continue
            first = max(0, np.searchsorted(self.motor.times, lower) - 1)
            last = min(len(self.motor.times), np.searchsorted(self.motor.times, upper, side="right") + 1)
            times = self.motor.times[first:last]
            progress = direction * self.motor.angles[first:last]
            if (
                np.any(np.diff(progress) < 0) or np.any(np.diff(times) > self.motor.max_gap_ns)
                or self.motor.segments[first] != self.motor.segments[last - 1]
            ):
                raise ValueError("稳态 I 区间内的 HOME 角度不连续")
            origin = times[0]
            bounds = np.interp([lower - origin, upper - origin], times - origin, progress)
            phase = 360 * np.arange(int(np.ceil(bounds[0] / 360)), int(np.floor(bounds[1] / 360)) + 1)
            unique, positions = np.unique(progress, return_index=True)
            edges = np.rint(np.interp(phase, unique, times[positions] - origin)).astype(np.int64)
            edges += origin - self.motor.offset_ns
            intervals.extend(zip(edges[:-1], edges[1:]))
        if not intervals:
            raise ValueError("雷达与稳态电机没有共同覆盖的完整 HOME 转圈")
        return np.asarray(intervals, dtype=np.int64)
