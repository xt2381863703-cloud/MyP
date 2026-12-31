#!/usr/bin/python3
import csv
import json
import os
import shutil
import sys
import tempfile
from bisect import bisect_left, bisect_right
from contextlib import ExitStack
from fcntl import LOCK_EX, flock
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple, Optional

import numpy as np
import rosbag
import yaml


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_init.radar import RADAR_NAME
from data_init.ros_export import EXTRINSICS, SensorTiming, export_imu, export_lidar, lidar_points
from data_init.sweeps import RawRadarTimeline, RotationSettings


CONFIG_PATH = Path(__file__).resolve().with_name("config.yaml")
IMU_TYPE = "sensor_msgs/Imu"
ALIGNMENT_FORMAT = 3
BAG_NAME = "preparation_data.bag"
INDEX_NAME = "preparation_alignment.jsonl"
RADAR_FILES = (
    RADAR_NAME, "radar_frames.csv", "motor_angles.csv", "motor_time.csv", "esp_gpio_events.csv",
    "adc_data.json", "radar_config.yaml", "rotation_clock_report.json",
)
SENSOR_EXPORTS = (("/point_cloud_raw", "lidar.npz"), ("/lidar_imu", "lidar_imu.npz"))


class SensorMessage(NamedTuple):
    message_index: int
    timestamp_ns: int
    source_timestamp_ns: int
    header_timestamp_ns: Optional[int]
    bag_timestamp_ns: int
    scan_end_ns: Optional[int]


def read_config():
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    keys = {"input_dir", "output_dir", "n", "topics", "timing", "rotation"}
    if not isinstance(config, dict) or set(config) != keys:
        raise ValueError(f"{CONFIG_PATH} 必须且只能包含 {', '.join(sorted(keys))}")
    for key in ("input_dir", "output_dir"):
        value = config[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} 必须是非空路径")
    config["input_dir"] = (CONFIG_PATH.parent / Path(config["input_dir"]).expanduser()).resolve()
    config["output_dir"] = Path(config["output_dir"].lstrip("/"))
    n = config["n"]
    if type(n) is not int or n < 1:
        raise ValueError("n 必须是正整数")
    topics = config["topics"]
    if topics is not None:
        if not isinstance(topics, list) or any(
            not isinstance(topic, str) or not topic.strip() for topic in topics
        ):
            raise ValueError("topics 必须为 null 或由非空话题名组成的列表")
        if len(topics) != len(set(topics)):
            raise ValueError("topics 不能包含重复话题")
    config["timing"] = SensorTiming.read(config["timing"])
    config["rotation"] = RotationSettings.read(config["rotation"])
    return config


def find_captures(input_dir):
    if (input_dir / "radar_frames.csv").is_file():
        return [input_dir]
    captures = sorted(
        path for path in input_dir.iterdir() if (path / "radar_frames.csv").is_file()
    )
    if not captures:
        raise ValueError(f"{input_dir} 下没有包含 radar_frames.csv 的采集目录")
    return captures


def find_file(capture, pattern):
    matches = [path for path in capture.glob(pattern) if path.is_file()]
    if len(matches) != 1:
        raise ValueError(f"{capture} 中需要一个 {pattern} 文件，找到 {len(matches)} 个")
    return matches[0]


def topic_policy(topic, msg_type, timing):
    if topic == "/point_cloud_raw" and msg_type == "sensor_msgs/PointCloud2":
        return "scan_overlap", "point_timestamp", timing.lidar_offset_ns or 0
    if topic == "/scan" and msg_type == "sensor_msgs/LaserScan":
        return "lidar_scan_nearest", "header_stamp", timing.lidar_offset_ns or 0
    if msg_type == IMU_TYPE:
        if topic == "/lidar_imu" or topic.startswith("/lidar_imu/"):
            return "imu_interval", "lidar_packet_tail_proxy", timing.imu_offset_ns
        return "imu_interval", "header_stamp", 0
    if topic.startswith("/camera/"):
        return "camera_nearest", "header_stamp", timing.camera_offset_ns or 0
    return "nearest", "header_or_bag_time", 0


def scan_times(msg, header_time):
    times = lidar_points(msg)["timestamp"]
    valid = np.isfinite(times) & (times > 0)
    if not valid.any():
        raise ValueError("/point_cloud_raw 包含无有效逐点时间的扫描")
    start = round(float(times[valid].min()) * 1e9)
    end = round(float(times[valid].max()) * 1e9)
    if max(abs(start - header_time), abs(end - header_time)) >= 1_000_000_000:
        raise ValueError("/point_cloud_raw 的逐点时间与消息头时钟不一致")
    return start, end


def extract_bag(source, destination, requested_topics, ranges, timing):
    starts, ends = map(list, zip(*ranges))

    def overlaps(first, last):
        index = bisect_right(starts, last) - 1
        return index >= 0 and ends[index] >= first

    with rosbag.Bag(str(source)) as bag:
        available = bag.get_type_and_topic_info().topics
        topics = sorted(available) if requested_topics is None else requested_topics
        missing = sorted(set(topics).difference(available))
        if missing:
            raise ValueError(f"{source} 缺少话题 {', '.join(missing)}")
        policies = {topic: topic_policy(topic, available[topic].msg_type, timing) for topic in topics}
        messages = {topic: [] for topic in topics}

        with rosbag.Bag(str(destination), "w") as extracted:
            records = bag.read_messages(topics=topics, raw=True, return_connection_header=True) if topics else ()
            for topic, raw, record_time, connection in records:
                mode, _, offset = policies[topic]
                message_class = raw[4]
                bag_timestamp_ns = record_time.to_nsec()
                msg = message_class().deserialize(raw[1]) if message_class._has_header else None
                header = (msg.header.stamp.to_nsec() or None) if msg is not None else None
                scan_end = None
                if mode == "nearest":
                    raw_stamp = header if header is not None else bag_timestamp_ns
                elif header is None:
                    raise ValueError(f"{topic} 缺少有效的 header.stamp")
                elif mode == "scan_overlap":
                    raw_stamp, raw_end = scan_times(msg, header)
                    scan_end = raw_end + offset
                else:
                    raw_stamp = header
                timestamp = raw_stamp + offset

                if mode == "scan_overlap":
                    keep = overlaps(timestamp, scan_end)
                elif mode == "imu_interval":
                    keep = timestamp <= ends[-1]
                elif mode == "camera_nearest":
                    keep = overlaps(timestamp - timing.camera_max_delta_ns, timestamp + timing.camera_max_delta_ns)
                else:
                    keep = overlaps(timestamp, timestamp)
                if keep:
                    samples = messages[topic]
                    samples.append(SensorMessage(len(samples), timestamp, raw_stamp, header, bag_timestamp_ns, scan_end))
                    extracted.write(topic, raw, record_time, raw=True, connection_header=connection)

    for samples in messages.values():
        samples.sort(key=lambda sample: sample.timestamp_ns)
    return messages, policies


def nearest_messages(samples, stamps, timestamp_ns, n, before, after):
    if not stamps:
        return []
    center = bisect_left(stamps, timestamp_ns)
    if center == len(stamps) or (
        center > 0 and timestamp_ns - stamps[center - 1] <= stamps[center] - timestamp_ns
    ):
        center -= 1
    start = max(0, center - before)
    end = center + after + 1
    if n % 2:
        return samples[start:end]
    return samples[start:center] + samples[center + 1:end]


def write_adc(path, timeline, rows):
    frame_bytes = timeline.frame_bytes
    runs = np.split(rows, np.flatnonzero(np.diff(rows) != 1) + 1)
    with timeline.binary.open("rb") as source, path.open("xb") as output:
        for run in runs:
            source.seek(int(run[0]) * frame_bytes)
            remaining = len(run) * frame_bytes
            while remaining:
                block = source.read(min(remaining, 1024 * 1024))
                if not block:
                    raise ValueError(f"{timeline.binary} 在提取所选 ADC 帧时提前结束")
                output.write(block)
                remaining -= len(block)


def bracket_indices(times, ranges):
    selected = np.zeros(len(times), dtype=bool)
    for lower, upper in ranges:
        begin = max(0, np.searchsorted(times, lower, side="left") - 1)
        end = np.searchsorted(times, upper, side="right") + 1
        selected[begin:end] = True
    return np.flatnonzero(selected)


def write_radar_bundle(capture, output, timeline, rows, ranges):
    write_adc(output / RADAR_NAME, timeline, rows)
    with (capture / "radar_frames.csv").open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source)
        with (output / "radar_frames.csv").open("x", encoding="utf-8", newline="") as destination:
            writer = csv.writer(destination)
            writer.writerow(next(reader))
            keep = set(rows.tolist())
            writer.writerows(row for index, row in enumerate(reader) if index in keep)

    motor = timeline.motor
    motor_ranges = [(start + motor.offset_ns, end + motor.offset_ns) for start, end in ranges]
    indices = bracket_indices(motor.times, motor_ranges)
    with (output / "motor_angles.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("timestamp_ns", "angle_home_deg", "clock_segment"))
        writer.writerows(zip(
            motor.times[indices].tolist(), motor.angles[indices].tolist(), motor.segments[indices].tolist(),
        ))

    for name, key in (("motor_time.csv", "timestamp_ns"), ("esp_gpio_events.csv", "edge_realtime_ns")):
        with (capture / name).open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            records = list(reader)
        selected = set()
        groups = ("I", "D") if name == "esp_gpio_events.csv" else (None,)
        for kind in groups:
            group = [
                (int(row[key]), index) for index, row in enumerate(records)
                if row[key] and (kind is None or row["kind"] == kind)
            ]
            group.sort()
            times = np.asarray([item[0] for item in group], dtype=np.int64)
            selected.update(group[index][1] for index in bracket_indices(times, motor_ranges))
        if name == "esp_gpio_events.csv":
            selected.update(index for index, row in enumerate(records) if row["kind"] == "RADAR_STOP")
        with (output / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records[index] for index in sorted(selected))

    metadata = {
        "radar_bin": RADAR_NAME,
        "frame_bytes": timeline.frame_bytes,
        "frames_written": len(rows),
        "data_bytes": len(rows) * timeline.frame_bytes,
        "first_hardware_frame_index": int(timeline.frame_indices[rows[0]]),
        "last_hardware_frame_index": int(timeline.frame_indices[rows[-1]]),
        "sweep_intervals_ns": timeline.intervals.tolist(),
        "motor_time_offset_ns": motor.offset_ns,
        "max_motor_gap_ns": motor.max_gap_ns,
    }
    source_metadata = timeline.metadata
    metadata["motor_steps_per_rev"] = source_metadata["motor_steps_per_rev"]
    metadata["hardware_trigger"] = {
        key: source_metadata["hardware_trigger"][key] for key in ("start", "motor_start", "stop")
    }
    (output / "adc_data.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (output / "radar_config.yaml").write_text(yaml.safe_dump({"radar": timeline.waveform}), encoding="utf-8")
    shutil.copyfile(capture / "rotation_clock_report.json", output / "rotation_clock_report.json")


def write_alignment(path, timeline, rows, files, messages, policies, n, timing):
    stamps = {topic: [sample.timestamp_ns for sample in samples] for topic, samples in messages.items()}
    scan_ends = {
        topic: list(accumulate((sample.scan_end_ns for sample in samples), max))
        for topic, samples in messages.items() if policies[topic][0] == "scan_overlap"
    }
    metadata = {
        "format": ALIGNMENT_FORMAT,
        "radar_bin": RADAR_NAME,
        "source_radar_bin": str(timeline.binary),
        "radar_frame_bytes": timeline.frame_bytes,
        "radar_frame_count": len(rows),
        "radar_timestamp_source": "estimated_adc_mid",
        "motor_angle_reference": timeline.angle_reference,
        "sensor_bag": BAG_NAME,
        "files": files,
        "n": n,
        "camera_max_delta_ns": timing.camera_max_delta_ns,
        "camera_offset_ns": timing.camera_offset_ns,
        "lidar_offset_ns": timing.lidar_offset_ns,
        "lidar_imu_delay_ns": timing.lidar_imu_delay_ns,
        "topics": {
            topic: {"mode": mode, "timestamp_source": source, "applied_offset_ns": offset}
            for topic, (mode, source, offset) in policies.items()
        },
        "message_fields": SensorMessage._fields,
        "message_index_base": 0,
        "message_index_order": "per_topic_in_sensor_bag",
        "sweeps": timeline.intervals.tolist(),
    }
    motor_angles = timeline.motor.angles_at(timeline.mids[rows])
    previous_sweep = -1
    lower_ns = None
    with path.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(metadata) + "\n")
        for index, (raw_row, motor_angle) in enumerate(zip(rows.tolist(), motor_angles.tolist())):
            sweep = int(timeline.sweep_ids[raw_row])
            sweep_start = int(timeline.intervals[sweep, 0])
            if previous_sweep < 0 or (sweep != previous_sweep and sweep_start != timeline.intervals[previous_sweep, 1]):
                lower_ns = sweep_start
            timestamp = int(timeline.mids[raw_row])
            before = n // 2 if index > 0 else 0
            after = n // 2 if index + 1 < len(rows) else 0
            aligned = {}
            camera_delta = {}
            for topic, samples in messages.items():
                mode = policies[topic][0]
                times = stamps[topic]
                if mode == "imu_interval":
                    selected = samples[bisect_right(times, lower_ns):bisect_right(times, timestamp)]
                elif mode == "scan_overlap":
                    start = bisect_right(scan_ends[topic], lower_ns)
                    stop = bisect_right(times, timestamp)
                    selected = [sample for sample in samples[start:stop] if sample.scan_end_ns > lower_ns]
                else:
                    selected = nearest_messages(samples, times, timestamp, n, before, after)
                    if mode == "camera_nearest":
                        selected = [sample for sample in selected if abs(sample.timestamp_ns - timestamp) <= timing.camera_max_delta_ns]
                        camera_delta[topic] = [sample.timestamp_ns - timestamp for sample in selected]
                aligned[topic] = selected
            row = {
                "frame_index": int(timeline.frame_indices[raw_row]),
                "sweep_index": sweep,
                "timestamp_ns": timestamp,
                "interval_start_ns": lower_ns,
                "adc_start_ns": int(timeline.starts[raw_row]),
                "adc_end_ns": int(timeline.ends[raw_row]),
                "motor_angle_adc_mid_deg": motor_angle,
                "byte_offset": index * timeline.frame_bytes,
                "source_byte_offset": raw_row * timeline.frame_bytes,
                "topics": aligned,
                "camera_delta_ns": camera_delta,
            }
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            lower_ns, previous_sweep = timestamp, sweep


def prepare_capture(capture, output, n, topics, rotation, timing):
    source_bag = find_file(capture, "*.bag")
    timeline = RawRadarTimeline(capture, rotation)
    rows = np.flatnonzero(timeline.sweep_ids >= 0)
    intervals = timeline.intervals
    groups = np.split(intervals, np.flatnonzero(intervals[:-1, 1] != intervals[1:, 0]) + 1)
    ranges = [(int(group[0, 0]), int(group[-1, 1])) for group in groups]
    write_radar_bundle(capture, output, timeline, rows, ranges)
    messages, policies = extract_bag(
        source_bag, output / BAG_NAME, topics, ranges, timing,
    )
    files = [BAG_NAME, *RADAR_FILES]
    exports = [(topic, name) for topic, name in SENSOR_EXPORTS if messages.get(topic)]
    if exports:
        with rosbag.Bag(str(output / BAG_NAME)) as bag:
            for topic, name in exports:
                args = SimpleNamespace(
                    timing=timing, extrinsics=EXTRINSICS, topic=topic,
                    child_frame="hesai_lidar", stride=8,
                )
                with (output / name).open("xb") as stream:
                    if topic == "/point_cloud_raw":
                        export_lidar(bag, args, stream, intervals)
                    else:
                        export_imu(bag, args, stream)
                files.append(name)
    files.append(INDEX_NAME)
    write_alignment(output / INDEX_NAME, timeline, rows, files, messages, policies, n, timing)
    return files, len(rows), {topic: len(samples) for topic, samples in messages.items()}


def main():
    if len(sys.argv) != 1:
        raise ValueError(f"运行命令不接收参数，请编辑 {CONFIG_PATH}")
    config = read_config()
    captures = find_captures(config["input_dir"])
    results = []
    pending = []
    locked_outputs = set()
    with ExitStack() as lock, ExitStack() as stages, ExitStack() as cleanup:
        for capture in captures:
            capture_root = capture.resolve()
            output_root = (capture_root / config["output_dir"]).resolve()
            if capture_root not in output_root.parents:
                raise ValueError(f"output_dir 必须是采集目录 {capture_root} 的子目录")
            if output_root in locked_outputs:
                raise ValueError(f"多个采集目录共用输出目录 {output_root}")
            output_root.mkdir(parents=True, exist_ok=True)
            output_fd = os.open(output_root, os.O_RDONLY | os.O_DIRECTORY)
            lock.callback(os.close, output_fd)
            flock(output_fd, LOCK_EX)
            locked_outputs.add(output_root)
            index_path = output_root / INDEX_NAME
            radar_path = output_root / RADAR_NAME
            output_paths = tuple(output_root / name for name in (
                BAG_NAME, *RADAR_FILES, *(name for _, name in SENSOR_EXPORTS), INDEX_NAME,
            ))
            existing = [path for path in output_paths if os.path.lexists(path)]
            if existing:
                if index_path not in existing:
                    raise ValueError(f"{output_root} 的对齐产物不完整，请为本次提取设置新的 output_dir")
                with index_path.open(encoding="utf-8") as stream:
                    header = json.loads(stream.readline())
                if header.get("format") != ALIGNMENT_FORMAT:
                    raise ValueError(f"{index_path} 使用旧格式，请为本次提取设置新的 output_dir")
                expected = {BAG_NAME, *RADAR_FILES, INDEX_NAME}
                listed = set(header.get("files", ()))
                if (
                    not expected <= listed or listed != {path.name for path in existing}
                    or not all(path.is_file() for path in existing) or header["radar_bin"] != radar_path.name
                    or radar_path.stat().st_size != header["radar_frame_count"] * header["radar_frame_bytes"]
                ):
                    raise ValueError(f"{output_root} 的对齐产物不完整，请为本次提取设置新的 output_dir")
                print(f"跳过提取 {capture.name}，已有文件 {', '.join(map(str, existing))}")
                continue
            staged = Path(stages.enter_context(tempfile.TemporaryDirectory(prefix=".preparation-", dir=output_root)))
            files, frames, counts = prepare_capture(
                capture, staged, config["n"], config["topics"], config["rotation"], config["timing"],
            )
            pending.extend((staged / name, output_root / name) for name in files)
            results.append((output_root, frames, counts))
        for staged_path, final_path in pending:
            if os.path.lexists(final_path):
                raise FileExistsError(f"输出文件已存在：{final_path}")
            staged_path.rename(final_path)
            cleanup.callback(final_path.unlink, missing_ok=True)
        cleanup.pop_all()

    for output_root, frames, counts in results:
        details = ", ".join(f"{topic}={count}" for topic, count in counts.items())
        print(f"{output_root}  雷达帧数 {frames}  提取消息 {sum(counts.values())}")
        if details:
            print(details)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, csv.Error, rosbag.ROSBagException, yaml.YAMLError) as error:
        raise SystemExit(f"数据预处理失败：{error}") from error
