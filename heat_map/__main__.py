import csv
import sys
from pathlib import Path

import numpy as np
import yaml

from data_init.radar_hardware import read_hardware_config
from data_init.sweeps import RotationSettings

from .range_azimuth import read_heatmaps, write_heatmaps


CONFIG_PATH = Path(__file__).resolve().with_name("config.yaml")


def config_path(value, key):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} 必须是非空路径")
    return CONFIG_PATH.parent / Path(value).expanduser()


def read_settings():
    settings = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    keys = {"capture_dirs", "output", "seed", "hardware_config_dir", "imaging", "rotation_config"}
    if not isinstance(settings, dict) or set(settings) != keys:
        raise ValueError(f"{CONFIG_PATH} 必须且只能包含 {', '.join(sorted(keys))}")
    captures = settings["capture_dirs"]
    if not isinstance(captures, list) or not captures:
        raise ValueError("capture_dirs 必须是非空的采集目录列表")
    settings["capture_dirs"] = [config_path(path, "capture_dirs").resolve() for path in captures]

    output = config_path(settings["output"], "output")
    output = output.parent.resolve() / output.name
    if output.suffix.lower() != ".png":
        raise ValueError("output 必须使用 .png 扩展名")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"输出已存在：{output}")
    settings["output"] = output

    seed = settings["seed"]
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError("seed 必须是 null 或非负整数")
    for key in ("hardware_config_dir", "rotation_config"):
        settings[key] = config_path(settings[key], key).resolve()
    return settings


def main():
    if len(sys.argv) != 1:
        raise ValueError(f"运行命令不接收参数，请编辑 {CONFIG_PATH}")

    settings = read_settings()
    seed = np.random.SeedSequence(settings["seed"])
    rng = np.random.default_rng(seed)
    config = {"radar": read_hardware_config(settings["hardware_config_dir"]), "imaging": settings["imaging"]}
    rotation_config = yaml.safe_load(settings["rotation_config"].read_text(encoding="utf-8"))["rotation"]
    rotation = RotationSettings.read(rotation_config)
    groups = [read_heatmaps(path, config, rotation, rng) for path in settings["capture_dirs"]]
    write_heatmaps(settings["output"], groups, config["imaging"])

    print(f"随机种子：{seed.entropy}")
    for group in groups:
        sweeps = "、".join(f"{sweep.index}（{sweep.frames} 帧）" for sweep in group.sweeps)
        print(f"{group.directory}：圈索引 {sweeps}")
    print(f"RA 热图：{settings['output']}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, csv.Error, yaml.YAMLError) as error:
        raise SystemExit(f"RA 热图生成失败：{error}") from error
