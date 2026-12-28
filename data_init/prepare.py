#!/usr/bin/python3
import csv
import json
import os
import sys
from bisect import bisect_left, bisect_right
from contextlib import ExitStack
from decimal import Decimal, InvalidOperation
from fcntl import LOCK_EX, flock
from pathlib import Path
from typing import NamedTuple

import rosbag
import yaml


CONFIG_PATH = Path(__file__).resolve().with_name("config.yaml")
IMU_TYPE = "sensor_msgs/Imu"


class RadarFrame(NamedTuple):
    frame_index: int
    timestamp_ns: int


class SensorMessage(NamedTuple):
    message_index: int
    timestamp_ns: int
    bag_timestamp_ns: int


def read_config():
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    keys = {"input_dir", "output_dir", "n", "topics"}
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
    return config


def find_captures(input_dir):
    if (input_dir / "radar_time.txt").is_file():
        return [input_dir]
    captures = sorted(
        path for path in input_dir.iterdir() if (path / "radar_time.txt").is_file()
    )
    if not captures:
        raise ValueError(f"{input_dir} 下没有包含 radar_time.txt 的采集目录")
    return captures


def find_file(capture, pattern):
    matches = [path for path in capture.glob(pattern) if path.is_file()]
    if len(matches) != 1:
        raise ValueError(f"{capture} 中需要一个 {pattern} 文件，找到 {len(matches)} 个")
    return matches[0]


def read_radar_frames(capture, radar_bin):
    metadata_path = capture / "adc_data.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    frame_bytes = metadata.get("frame_bytes") if isinstance(metadata, dict) else None
    if type(frame_bytes) is not int or frame_bytes < 1:
        raise ValueError(f"{metadata_path} 缺少有效的 frame_bytes")

    frames = []
    time_path = capture / "radar_time.txt"
    with time_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["frame_index", "timestamp"]:
            raise ValueError(f"{time_path} 需要 frame_index,timestamp 表头")
        for row in reader:
            try:
                frame_index = int(row["frame_index"])
                ns = Decimal(row["timestamp"]) * 1_000_000_000
                if not ns.is_finite() or ns < 0 or ns != ns.to_integral_value():
                    raise ValueError
                timestamp_ns = int(ns)
            except (InvalidOperation, TypeError, ValueError) as error:
                raise ValueError(f"{time_path} 第 {reader.line_num} 行的帧号或时间戳无效") from error
            if frame_index < 0 or (
                frames and (
                    frame_index <= frames[-1].frame_index
                    or timestamp_ns <= frames[-1].timestamp_ns
                )
            ):
                raise ValueError(f"{time_path} 第 {reader.line_num} 行的帧号或时间戳未递增")
            frames.append(RadarFrame(frame_index, timestamp_ns))

    bin_size = radar_bin.stat().st_size
    if not frames or len(frames) * frame_bytes != bin_size:
        raise ValueError(
            f"{time_path} 的 {len(frames)} 帧 × {frame_bytes} 字节与 {radar_bin} 的 "
            f"{bin_size} 字节不匹配，或没有可对齐的雷达帧"
        )
    return frames, frame_bytes


def extract_bag(source, destination, requested_topics, first_ns, last_ns):
    with rosbag.Bag(str(source)) as bag:
        available = bag.get_type_and_topic_info().topics
        topics = sorted(available) if requested_topics is None else requested_topics
        missing = sorted(set(topics).difference(available))
        if missing:
            raise ValueError(f"{source} 缺少话题 {', '.join(missing)}")
        topic_types = {topic: available[topic].msg_type for topic in topics}
        messages = {topic: [] for topic in topics}

        with rosbag.Bag(str(destination), "w") as extracted:
            if topics:
                for topic, raw, record_time, connection in bag.read_messages(
                    topics=topics, raw=True, return_connection_header=True
                ):
                    raw_bytes = raw[1]
                    message_class = raw[4]
                    bag_timestamp_ns = record_time.to_nsec()
                    timestamp_ns = bag_timestamp_ns
                    if message_class._has_header:
                        header = message_class().deserialize(raw_bytes).header
                        timestamp_ns = header.stamp.to_nsec() or bag_timestamp_ns
                    if first_ns <= timestamp_ns <= last_ns:
                        samples = messages[topic]
                        samples.append(SensorMessage(len(samples), timestamp_ns, bag_timestamp_ns))
                        extracted.write(topic, raw, record_time, raw=True, connection_header=connection)

    for samples in messages.values():
        samples.sort(key=lambda sample: sample.timestamp_ns)
    return messages, topic_types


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


def write_alignment(path, radar_bin, frames, frame_bytes, bag_name, messages, topic_types, n):
    modes = {
        topic: "imu_interval" if msg_type == IMU_TYPE else "nearest"
        for topic, msg_type in topic_types.items()
    }
    timestamps = {
        topic: [sample.timestamp_ns for sample in samples] for topic, samples in messages.items()
    }
    imu_positions = {topic: 0 for topic, mode in modes.items() if mode == "imu_interval"}
    metadata = {
        "radar_bin": str(radar_bin),
        "radar_frame_bytes": frame_bytes,
        "sensor_bag": bag_name,
        "n": n,
        "topic_modes": modes,
        "message_fields": SensorMessage._fields,
        "message_index_base": 0,
        "message_index_order": "per_topic_in_sensor_bag",
        "timestamp_policy": "header.stamp if present and nonzero, otherwise bag record time",
    }
    with path.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(metadata) + "\n")
        for index, frame in enumerate(frames):
            before = n // 2 if index > 0 else 0
            after = n // 2 if index + 1 < len(frames) else 0
            aligned = {}
            for topic, samples in messages.items():
                stamps = timestamps[topic]
                if topic in imu_positions:
                    start = imu_positions[topic]
                    end = bisect_right(stamps, frame.timestamp_ns, lo=start)
                    aligned[topic] = samples[start:end]
                    imu_positions[topic] = end
                else:
                    aligned[topic] = nearest_messages(
                        samples, stamps, frame.timestamp_ns, n, before, after
                    )
            row = {
                "frame_index": frame.frame_index,
                "timestamp_ns": frame.timestamp_ns,
                "byte_offset": index * frame_bytes,
                "topics": aligned,
            }
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def prepare_capture(capture, extracted_bag, alignment, bag_name, n, topics):
    radar_bin = find_file(capture, "adc_data_Raw_*.bin")
    source_bag = find_file(capture, "*.bag")
    frames, frame_bytes = read_radar_frames(capture, radar_bin)
    messages, topic_types = extract_bag(
        source_bag, extracted_bag, topics, frames[0].timestamp_ns, frames[-1].timestamp_ns
    )
    write_alignment(
        alignment, radar_bin, frames, frame_bytes, bag_name, messages, topic_types, n,
    )
    return len(frames), {topic: len(samples) for topic, samples in messages.items()}


def main():
    if len(sys.argv) != 1:
        raise ValueError(f"运行命令不接收参数，请编辑 {CONFIG_PATH}")
    config = read_config()
    captures = find_captures(config["input_dir"])
    results = []
    pending = []
    locked_outputs = set()
    with ExitStack() as lock, ExitStack() as cleanup:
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
            bag_path = output_root / "preparation_data.bag"
            index_path = output_root / "preparation_alignment.jsonl"
            existing = [str(path) for path in (bag_path, index_path) if os.path.lexists(path)]
            if existing:
                print(f"跳过提取 {capture.name}，已有文件 {', '.join(existing)}")
                continue
            staged_bag = output_root / f".{bag_path.name}.tmp"
            staged_index = output_root / f".{index_path.name}.tmp"
            cleanup.callback(staged_bag.unlink, missing_ok=True)
            cleanup.callback(staged_index.unlink, missing_ok=True)
            frames, counts = prepare_capture(
                capture, staged_bag, staged_index, bag_path.name, config["n"], config["topics"]
            )
            pending.extend(((staged_bag, bag_path), (staged_index, index_path)))
            results.append((bag_path, index_path, frames, counts))
        for staged_path, final_path in pending:
            if os.path.lexists(final_path):
                raise FileExistsError(f"输出文件已存在：{final_path}")
            staged_path.rename(final_path)
            cleanup.callback(final_path.unlink, missing_ok=True)
        cleanup.pop_all()

    for bag_path, index_path, frames, counts in results:
        details = ", ".join(f"{topic}={count}" for topic, count in counts.items())
        print(f"{bag_path}  雷达帧数 {frames}  提取消息 {sum(counts.values())}")
        print(index_path)
        if details:
            print(details)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, csv.Error, rosbag.ROSBagException, yaml.YAMLError) as error:
        raise SystemExit(f"数据预处理失败：{error}") from error
