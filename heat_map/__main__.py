import csv
import sys
from pathlib import Path

import numpy as np
import yaml

from data_init.paths import configured_path, prepared_capture, read_capture_settings, read_yaml_mapping
from data_init.radar_hardware import read_hardware_config

from .range_azimuth import read_heatmaps, write_heatmaps


CONFIG_PATH = Path(__file__).resolve().with_name("config.yaml")


def read_settings(data_settings):
    settings = read_yaml_mapping(CONFIG_PATH)
    keys = {"capture_dirs", "output", "seed", "hardware_config_dir", "imaging"}
    if set(settings) != keys:
        raise ValueError(f"{CONFIG_PATH} 必须且只能包含 {', '.join(sorted(keys))}")
    captures = settings["capture_dirs"]
    if not isinstance(captures, list) or not captures:
        raise ValueError("capture_dirs 必须是非空的采集目录列表")
    settings["capture_dirs"] = [prepared_capture(CONFIG_PATH, path, "capture_dirs", data_settings) for path in captures]

    output = configured_path(CONFIG_PATH, settings["output"], "output")
    output = output.parent.resolve() / output.name
    if output.suffix.lower() != ".png":
        raise ValueError("output 必须使用 .png 扩展名")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"输出已存在：{output}")
    settings["output"] = output

    seed = settings["seed"]
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError("seed 必须是 null 或非负整数")
    settings["hardware_config_dir"] = configured_path(CONFIG_PATH, settings["hardware_config_dir"], "hardware_config_dir")
    return settings


def main():
    if len(sys.argv) != 1:
        raise ValueError(f"运行命令不接收参数，请编辑 {CONFIG_PATH}")

    data_settings = read_capture_settings()
    settings = read_settings(data_settings)
    seed = np.random.SeedSequence(settings["seed"])
    rng = np.random.default_rng(seed)
    config = {"radar": read_hardware_config(settings["hardware_config_dir"]), "imaging": settings["imaging"]}
    groups = [read_heatmaps(path, config, rng) for path in settings["capture_dirs"]]
    write_heatmaps(settings["output"], groups, config["imaging"], data_settings["output_dir"])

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
