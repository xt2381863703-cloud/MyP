import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from data_init.paths import (
    LIDAR_FILENAME, POSE_FILENAME, configured_path, prepared_capture, read_capture_settings, read_yaml_mapping,
)
from data_init.radar_hardware import motor_correction

from ..configuration import CONFIG_PATH as IMAGING_CONFIG
from ..configuration import CHECKPOINT_FILENAME, pre_output, processing_device
from ..radar.capture import read_config


CONFIG_PATH = Path(__file__).resolve().with_name("config.yaml")


def main():
    if len(sys.argv) != 1:
        raise ValueError(f"运行命令不接收参数，请编辑 {CONFIG_PATH}")
    settings = read_yaml_mapping(CONFIG_PATH)
    rows = settings["samples"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("samples 须包含至少一个训练采集及圈号")
    data_settings = read_capture_settings()
    samples = []
    for row in rows:
        directory = prepared_capture(CONFIG_PATH, row["capture_dir"], "samples.capture_dir", data_settings)
        sweep = row["sweep"]
        if type(sweep) is not int or sweep < 0:
            raise ValueError("samples.sweep 须为非负圈号")
        lidar = row.get("lidar_file")
        lidar_path = directory / LIDAR_FILENAME if lidar is None else configured_path(CONFIG_PATH, lidar, "samples.lidar_file")
        samples.append((directory, directory / POSE_FILENAME, lidar_path, sweep))

    directory = samples[0][0]
    if settings["output_capture_dir"] is not None:
        directory = prepared_capture(CONFIG_PATH, settings["output_capture_dir"], "output_capture_dir", data_settings)
    output = pre_output(directory, CHECKPOINT_FILENAME, ".pt")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"输出已存在：{output}")

    for key in ("epochs", "steps_per_sweep", "seed"):
        minimum = 0 if key == "seed" else 1
        if type(settings[key]) is not int or settings[key] < minimum:
            raise ValueError(f"{key} 须为至少 {minimum} 的整数")
    learning_rate = settings["learning_rate"]
    if type(learning_rate) not in (int, float) or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate 须为有限正数")
    fit, geometry_only = settings["fit_motor_angle"], settings["geometry_only"]
    if type(fit) is not bool or type(geometry_only) is not bool:
        raise ValueError("fit_motor_angle 和 geometry_only 须为布尔值")
    correction = settings["motor_angle_correction_deg"]
    if fit and correction is not None:
        raise ValueError("启用 fit_motor_angle 时须将 motor_angle_correction_deg 设为 null")
    if not fit and correction is None:
        correction = data_settings["pose_estimation"].get("motor_angle_correction_deg", 0.0)
    if correction is not None:
        correction = motor_correction(correction)

    training = settings["training"]
    azimuths = training["azimuths_per_step"]
    ratio, fraction, regularization = (training[key] for key in (
        "min_peak_to_background", "min_peak_fraction", "echo_regularization",
    ))
    if (
        type(azimuths) is not int or azimuths < 1 or not np.isfinite([ratio, fraction, regularization]).all()
        or ratio < 1 or not 0 <= fraction <= 1 or regularization < 0
    ):
        raise ValueError("训练的方位抽样、峰背景比、有效回波阈值或回波正则参数无效")
    config = read_config(IMAGING_CONFIG, data_settings)
    config["training"] = training

    from .training import train

    train(SimpleNamespace(
        sample=samples, output=output, epochs=settings["epochs"], steps_per_sweep=settings["steps_per_sweep"],
        learning_rate=learning_rate, seed=settings["seed"], geometry_only=geometry_only, fit_motor_angle=fit,
        motor_angle_correction_deg=correction, device=processing_device(settings["device"]),
    ), config)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, OverflowError, csv.Error, yaml.YAMLError) as error:
        raise SystemExit(f"网络训练失败：{error}") from error
