import json
import os
import tempfile
from contextlib import ExitStack
from fcntl import LOCK_EX, flock
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rosbag

from preparation.io.output import publish_outputs
from preparation.pose.motion import estimate_poses

from .bag_processing import ALIGNMENT_FORMAT, BAG_NAME, INDEX_NAME, extract_bag, write_alignment
from .paths import CONFIG_PATH, IMU_FILENAME, POSE_FILENAME, capture_output_dir, find_captures, read_capture_settings
from .radar import RADAR_NAME, read_capture_hardware
from .radar_bundle import RADAR_FILES, write_radar_bundle
from .radar_hardware import motor_correction, radar_processing_config, read_hardware_config
from .ros_export import SENSOR_EXPORTS, SensorTiming, export_sensor
from .sweeps import RawRadarTimeline, RotationSettings


REQUIRED_EXTRACTION_FILES = {BAG_NAME, *RADAR_FILES, INDEX_NAME}


def read_pose_settings(settings):
    defaults = {
        "stationary_start_s": 0.0, "stationary_duration_s": 2.0, "imu_time_offset_s": 0.0,
        "motor_angle_correction_deg": 0.0, "range_min_m": 0.35, "range_max_m": 5.49,
    }
    if not isinstance(settings, dict) or settings.keys() - (defaults.keys() | {"imu_filename"}):
        raise ValueError("pose_estimation 须为包含 IMU 文件名、时序、角度及距离设置的映射")
    imu_filename = settings.get("imu_filename", IMU_FILENAME)
    if (
        not isinstance(imu_filename, str) or not imu_filename.strip()
        or imu_filename in (".", "..") or Path(imu_filename).name != imu_filename
    ):
        raise ValueError("pose_estimation.imu_filename 须为提取目录下的文件名")
    options = {key: settings.get(key, default) for key, default in defaults.items()}
    if any(type(value) not in (int, float) or not np.isfinite(value) for value in options.values()):
        raise ValueError("pose_estimation 的时序、角度及距离设置须为有限数值")
    if options["stationary_start_s"] < 0 or options["stationary_duration_s"] < 0.5:
        raise ValueError("静止段起点须非负且时长至少为 0.5 s")
    options["motor_angle_correction_deg"] = motor_correction(options["motor_angle_correction_deg"])
    if not 0 < options["range_min_m"] < options["range_max_m"]:
        raise ValueError("多普勒距离区间须为两个递增的正数")
    return SimpleNamespace(imu_filename=imu_filename, **options)


def read_config():
    config = read_capture_settings()
    keys = {"input_dir", "output_dir", "n", "topics", "timing", "rotation", "radar", "pose_estimation"}
    if set(config) != keys:
        raise ValueError(f"{CONFIG_PATH} 必须且只能包含 {', '.join(sorted(keys))}")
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
    config["pose_estimation"] = read_pose_settings(config["pose_estimation"])
    return config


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
    exports = [(task, name) for task, (topic, name) in SENSOR_EXPORTS.items() if messages.get(topic)]
    if exports:
        with rosbag.Bag(str(output / BAG_NAME)) as bag:
            for task, name in exports:
                with (output / name).open("xb") as stream:
                    export_sensor(task, bag, stream, timing, intervals=intervals)
                files.append(name)
    files.append(INDEX_NAME)
    write_alignment(output / INDEX_NAME, timeline, rows, files, messages, policies, n, timing)
    return files, len(rows), {topic: len(samples) for topic, samples in messages.items()}


def estimate_capture_pose(radar_dir, output_root, staged, settings, radar):
    imu_dir = radar_dir if settings.imu_filename == IMU_FILENAME else output_root
    imu = imu_dir / settings.imu_filename
    if not imu.is_file():
        raise FileNotFoundError(f"缺少位姿估计所需的 IMU 文件：{output_root / settings.imu_filename}")
    args = SimpleNamespace(**vars(settings), capture=radar_dir, imu=imu, output=staged / POSE_FILENAME)
    config = {"radar": radar, "imaging": {"range_min_m": settings.range_min_m, "range_max_m": settings.range_max_m}}
    try:
        estimate_poses(args, config)
    except ValueError as error:
        raise ValueError(f"{output_root} 位姿估计失败：{error}") from error


def existing_extraction(output_root, hardware):
    output_names = (BAG_NAME, *RADAR_FILES, *(name for _, name in SENSOR_EXPORTS.values()), INDEX_NAME)
    existing = {name: output_root / name for name in output_names if os.path.lexists(output_root / name)}
    if not existing:
        return existing
    if INDEX_NAME not in existing:
        raise ValueError(f"{output_root} 的对齐产物不完整，请为本次提取设置新的 output_dir")
    index_path = existing[INDEX_NAME]
    with index_path.open(encoding="utf-8") as stream:
        header = json.loads(stream.readline())
    if header.get("format") != ALIGNMENT_FORMAT:
        raise ValueError(f"{index_path} 使用旧格式，请为本次提取设置新的 output_dir")
    if (
        not REQUIRED_EXTRACTION_FILES <= existing.keys() or set(header.get("files", ())) != existing.keys()
        or not all(path.is_file() for path in existing.values()) or header["radar_bin"] != RADAR_NAME
        or existing[RADAR_NAME].stat().st_size != header["radar_frame_count"] * header["radar_frame_bytes"]
    ):
        raise ValueError(f"{output_root} 的对齐产物不完整，请为本次提取设置新的 output_dir")
    read_capture_hardware(output_root, hardware)
    if header["radar_frame_bytes"] != hardware["frame_bytes"]:
        raise ValueError(
            f"{index_path} 记录的 ADC 帧长 {header['radar_frame_bytes']} 与当前 "
            f"config_hdu 的帧长 {hardware['frame_bytes']} 不匹配"
        )
    return existing


def prepare_recordings():
    config = read_config()
    hardware = read_hardware_config()
    radar = radar_processing_config(config["radar"], hardware)
    captures = find_captures(config["input_dir"])
    results = []
    pending = []
    poses = []
    locked_outputs = set()
    with ExitStack() as lock, ExitStack() as stages:
        for capture in captures:
            output_root = capture_output_dir(capture, config["output_dir"])
            if output_root in locked_outputs:
                raise ValueError(f"多个采集目录共用输出目录 {output_root}")
            output_root.mkdir(parents=True, exist_ok=True)
            output_fd = os.open(output_root, os.O_RDONLY | os.O_DIRECTORY)
            lock.callback(os.close, output_fd)
            flock(output_fd, LOCK_EX)
            locked_outputs.add(output_root)
            pose_path = output_root / POSE_FILENAME
            if pose_path.is_symlink() or (pose_path.exists() and not pose_path.is_file()):
                raise FileExistsError(f"位姿输出路径已被占用：{pose_path}")
            existing = existing_extraction(output_root, hardware)
            if existing:
                print(f"跳过提取 {capture.name}，已有文件 {', '.join(map(str, existing.values()))}")
                if pose_path.is_file():
                    continue
            elif pose_path.is_file():
                raise FileExistsError(f"{output_root} 缺少雷达提取产物，但已存在 {pose_path}，请设置新的 output_dir")
            staged = Path(stages.enter_context(tempfile.TemporaryDirectory(prefix=".preparation-", dir=output_root)))
            if not existing:
                files, frames, counts = prepare_capture(
                    capture, staged, config["n"], config["topics"], config["rotation"], config["timing"], hardware,
                )
                pending.extend((staged / name, output_root / name) for name in files)
                results.append((output_root, frames, counts))
            radar_dir = output_root if existing else staged
            estimate_capture_pose(radar_dir, output_root, staged, config["pose_estimation"], radar)
            pending.append((staged / POSE_FILENAME, pose_path))
            poses.append(pose_path)
        publish_outputs(pending)

    for output_root, frames, counts in results:
        details = ", ".join(f"{topic}={count}" for topic, count in counts.items())
        print(f"{output_root}  雷达帧数 {frames}  提取消息 {sum(counts.values())}")
        if details:
            print(details)
    for pose_path in poses:
        print(f"位姿文件已写入 {pose_path}")
