#!/usr/bin/python3
import csv
import sys
from pathlib import Path

import rosbag
import yaml


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_init.paths import CONFIG_PATH
from data_init.pipeline import prepare_recordings


def main():
    if len(sys.argv) != 1:
        raise ValueError(f"运行命令不接收参数，请编辑 {CONFIG_PATH}")
    prepare_recordings()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, OverflowError, csv.Error, rosbag.ROSBagException, yaml.YAMLError) as error:
        raise SystemExit(f"数据预处理失败：{error}") from error
