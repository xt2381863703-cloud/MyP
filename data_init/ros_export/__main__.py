"""Offline ROS1 conversion. The inference entry point has no dependency on this module."""

import argparse
from pathlib import Path

import yaml

from preparation.io.output import new_output

from . import EXTRINSICS, TIMING_CONFIG, SensorTiming, export_imu, export_lidar


def main():
    import rosbag

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    lidar = commands.add_parser("lidar", help="导出训练和评估所需的激光点云")
    lidar.add_argument("--child-frame", default="hesai_lidar")
    lidar.add_argument("--topic", default="/point_cloud_raw")
    lidar.add_argument("--stride", type=int, default=8)
    imu = commands.add_parser("imu", help="单独导出 JT128 原始加速度和陀螺仪")
    for command in (lidar, imu):
        command.add_argument("bag", type=Path)
        command.add_argument("output", type=Path)
        command.add_argument("--extrinsics", type=Path, default=EXTRINSICS)
        command.add_argument("--timing-config", type=Path, default=TIMING_CONFIG)
    args = parser.parse_args()
    if args.command == "lidar" and args.stride < 1:
        parser.error("--stride 必须为正整数")
    args.timing = SensorTiming.read(yaml.safe_load(args.timing_config.read_text(encoding="utf-8"))["timing"])
    with rosbag.Bag(str(args.bag)) as bag, new_output(args.output) as output:
        count = (export_imu if args.command == "imu" else export_lidar)(bag, args, output)
    print(f"已导出 {count} 条记录到 {args.output}")


if __name__ == "__main__":
    main()
