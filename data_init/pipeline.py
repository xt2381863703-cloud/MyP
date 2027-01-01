import json
import os
import tempfile
from contextlib import ExitStack
from fcntl import LOCK_EX, flock
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rosbag
import yaml

from .bag_processing import ALIGNMENT_FORMAT, BAG_NAME, INDEX_NAME, extract_bag, write_alignment
from .radar import RADAR_NAME, read_capture_hardware
from .radar_bundle import RADAR_FILES, write_radar_bundle
from .radar_hardware import read_hardware_config
from .ros_export import EXTRINSICS, SensorTiming, export_imu, export_lidar
from .sweeps import RawRadarTimeline, RotationSettings


CONFIG_PATH = Path(__file__).resolve().with_name("config.yaml")
SENSOR_EXPORTS = (("/point_cloud_raw", "lidar.npz"), ("/lidar_imu", "lidar_imu.npz"))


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
    excluded_topics = config["topics"]
    if excluded_topics is not None:
        if not isinstance(excluded_topics, list) or any(
            not isinstance(topic, str) or not topic.strip() for topic in excluded_topics
        ):
            raise ValueError("topics 必须为 null 或由非空话题名组成的列表")
        if len(excluded_topics) != len(set(excluded_topics)):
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


def prepare_capture(capture, output, n, excluded_topics, rotation, timing, hardware=None):
    source_bag = find_file(capture, "*.bag")
    timeline = RawRadarTimeline(capture, rotation, hardware)
    rows = np.flatnonzero(timeline.sweep_ids >= 0)
    intervals = timeline.intervals
    groups = np.split(intervals, np.flatnonzero(intervals[:-1, 1] != intervals[1:, 0]) + 1)
    ranges = [(int(group[0, 0]), int(group[-1, 1])) for group in groups]
    write_radar_bundle(capture, output, timeline, rows, ranges)
    messages, policies = extract_bag(
        source_bag, output / BAG_NAME, excluded_topics, ranges, timing,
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


def prepare_recordings():
    config = read_config()
    hardware = read_hardware_config()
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
                read_capture_hardware(output_root, hardware)
                if header["radar_frame_bytes"] != hardware["frame_bytes"]:
                    raise ValueError(
                        f"{index_path} 记录的 ADC 帧长 {header['radar_frame_bytes']} 与当前 "
                        f"config_hdu 的帧长 {hardware['frame_bytes']} 不匹配"
                    )
                print(f"跳过提取 {capture.name}，已有文件 {', '.join(map(str, existing))}")
                continue
            staged = Path(stages.enter_context(tempfile.TemporaryDirectory(prefix=".preparation-", dir=output_root)))
            files, frames, counts = prepare_capture(
                capture, staged, config["n"], config["topics"], config["rotation"], config["timing"], hardware,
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
