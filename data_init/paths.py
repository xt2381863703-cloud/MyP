from pathlib import Path

import yaml

from .radar import RADAR_NAME


CONFIG_PATH = Path(__file__).resolve().with_name("config.yaml")
POSE_FILENAME = "poses.csv"
IMU_FILENAME = "lidar_imu.npz"
LIDAR_FILENAME = "lidar.npz"


def read_yaml_mapping(path):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{path} 须为映射")
    return config


def read_capture_settings():
    config = read_yaml_mapping(CONFIG_PATH)
    config["input_dir"] = configured_path(CONFIG_PATH, config.get("input_dir"), "input_dir").resolve()
    output_dir = config.get("output_dir")
    if not isinstance(output_dir, str) or not output_dir.strip():
        raise ValueError(f"{CONFIG_PATH} 的 output_dir 须为非空路径")
    config["output_dir"] = Path(output_dir.lstrip("/"))
    return config


def find_captures(input_dir):
    if (input_dir / "radar_frames.csv").is_file():
        return [input_dir]
    captures = sorted(path for path in input_dir.iterdir() if (path / "radar_frames.csv").is_file())
    if not captures:
        raise ValueError(f"{input_dir} 下没有包含 radar_frames.csv 的采集目录")
    return captures


def capture_output_dir(capture, output_dir):
    capture_root = capture.resolve()
    output_root = (capture_root / output_dir).resolve()
    if capture_root not in output_root.parents:
        raise ValueError(f"output_dir 必须是采集目录 {capture_root} 的子目录")
    return output_root


def configured_path(config_path, value, key):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} 须为非空路径")
    return config_path.parent / Path(value).expanduser()


def prepared_capture(config_path, value, key, data_settings):
    directory = configured_path(config_path, value, key).resolve()
    if not (directory / RADAR_NAME).is_file():
        directory = capture_output_dir(directory, data_settings["output_dir"])
    if not (directory / RADAR_NAME).is_file():
        raise FileNotFoundError(f"{directory} 缺少雷达提取产物，请先运行 /usr/bin/python3 -m data_init")
    return directory


def capture_name(directory, output_dir):
    parts = output_dir.parts
    if parts and directory.parts[-len(parts):] == parts:
        return directory.parents[len(parts) - 1].name
    return directory.name
