"""Offline ROS1 conversion. The inference entry point has no dependency on this module."""

import sys
from pathlib import Path

import rosbag
import yaml

from preparation.io.output import new_output

from ..paths import CONFIG_PATH as TIMING_CONFIG
from ..paths import configured_path, read_yaml_mapping
from . import EXTRINSICS, SENSOR_EXPORTS, SensorTiming, export_sensor


CONFIG_PATH = Path(__file__).resolve().with_name("config.yaml")


def main():
    if len(sys.argv) != 1:
        raise ValueError(f"运行命令不接收参数，请编辑 {CONFIG_PATH}")
    settings = read_yaml_mapping(CONFIG_PATH)
    task = settings["task"]
    if task not in SENSOR_EXPORTS:
        raise ValueError("task 须为 lidar 或 imu")
    source = configured_path(CONFIG_PATH, settings["bag"], "bag")
    destination = configured_path(CONFIG_PATH, settings["output"], "output")
    timing_path = TIMING_CONFIG
    if settings["timing_config"] is not None:
        timing_path = configured_path(CONFIG_PATH, settings["timing_config"], "timing_config")
    extrinsics = EXTRINSICS
    if settings["extrinsics"] is not None:
        extrinsics = configured_path(CONFIG_PATH, settings["extrinsics"], "extrinsics")
    timing = SensorTiming.read(read_yaml_mapping(timing_path)["timing"])
    lidar = settings["lidar"] if task == "lidar" else None
    if task == "lidar" and not isinstance(lidar, dict):
        raise ValueError("lidar 须为映射")
    with rosbag.Bag(str(source)) as bag, new_output(destination) as output:
        count = export_sensor(task, bag, output, timing, extrinsics, lidar=lidar)
    print(f"已导出 {count} 条记录到 {destination}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, rosbag.ROSBagException, yaml.YAMLError) as error:
        raise SystemExit(f"ROS 导出失败：{error}") from error
