import csv
import sys
from types import SimpleNamespace

import numpy as np
import yaml

from data_init.paths import (
    LIDAR_FILENAME, POSE_FILENAME, capture_name, configured_path, prepared_capture, read_capture_settings,
)
from data_init.radar_hardware import motor_correction

from .configuration import (
    CHECKPOINT_FILENAME, CONFIG_PATH, PNG_DIR, pre_output, processing_device, read_config,
)
from .radar.capture import Capture


def run_imaging(config, data_settings):
    from .radar.reconstruction import reconstruct

    settings = config["rf"]
    directory = prepared_capture(CONFIG_PATH, settings["capture_dir"], "rf.capture_dir", data_settings)
    capture = Capture(directory, directory / POSE_FILENAME, config)
    use_network = settings["use_network"]
    if type(use_network) is not bool:
        raise ValueError("rf.use_network 须为布尔值")
    png_dir = PNG_DIR / capture_name(directory, data_settings["output_dir"])
    visualized = settings["visualize_sweeps"]
    if (
        not isinstance(visualized, list) or any(type(sweep) is not int or sweep < 0 for sweep in visualized)
        or len(set(visualized)) != len(visualized)
    ):
        raise ValueError("rf.visualize_sweeps 须为无重复的非负圈号列表")
    if not use_network and not visualized:
        raise ValueError("无网络模式须在 rf.visualize_sweeps 中指定至少一个圈号")
    unknown = sorted(set(visualized).difference(capture.sweep_ids))
    if unknown:
        available = ", ".join(map(str, capture.sweep_ids))
        raise ValueError(f"转圈 {unknown} 无位姿覆盖。可用圈号：{available}")

    checkpoint = output = echo_output = correction = None
    include_baseline = False
    if use_network:
        checkpoint = pre_output(directory, CHECKPOINT_FILENAME, ".pt")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"缺少网络检查点：{checkpoint}")
        include_baseline, save_echo = settings["include_baseline"], settings["save_echo"]
        if type(include_baseline) is not bool or type(save_echo) is not bool:
            raise ValueError("rf.include_baseline 和 rf.save_echo 须为布尔值")
        output = pre_output(directory, "rf.npz", ".npz")
        if save_echo:
            echo_output = pre_output(directory, "echo.npz", ".npz")
    else:
        correction = motor_correction(data_settings["pose_estimation"].get("motor_angle_correction_deg", 0.0))

    stem = "rf" if use_network else "rf_baseline"
    reconstruct(SimpleNamespace(
        checkpoint=checkpoint, device=processing_device(settings["device"]), motor_angle_correction_deg=correction,
        include_baseline=include_baseline, output=output, echo_output=echo_output,
        png_outputs={sweep: png_dir / f"{stem}_{sweep}_panorama.png" for sweep in visualized},
    ), config, capture)


def run_material(task, settings, data_settings):
    from .learning.material import classify_material, train_material

    directory = prepared_capture(CONFIG_PATH, settings["capture_dir"], f"{task}.capture_dir", data_settings)
    output = pre_output(directory, settings["output_filename"], ".npz")
    if task == "train_material":
        rows = settings["samples"]
        if not isinstance(rows, list) or not rows:
            raise ValueError("material_training.samples 须包含至少一个 RF 文件和标签 CSV")
        samples = [
            (configured_path(CONFIG_PATH, row["rf_file"], "samples.rf_file"),
             configured_path(CONFIG_PATH, row["labels_file"], "samples.labels_file"), row["sweep"])
            for row in rows
        ]
        span, confidence = settings["min_view_span_deg"], settings["min_confidence"]
        if not 0 < span <= 180 or not 0 <= confidence <= 1:
            raise ValueError("材质观测覆盖角必须在 (0,180] 内，可信度须在 [0,1] 内")
        train_material(samples, output, np.deg2rad(span), confidence)
    else:
        rf = configured_path(CONFIG_PATH, settings["rf_file"], "material_classification.rf_file")
        model = configured_path(CONFIG_PATH, settings["model_file"], "material_classification.model_file")
        classify_material(rf, model, output, settings["sweep"])


def main():
    if len(sys.argv) != 1:
        raise ValueError(f"运行命令不接收参数，请编辑 {CONFIG_PATH}")
    data_settings = read_capture_settings()
    config = read_config(CONFIG_PATH, data_settings)
    task = config["task"]
    if task == "reconstruct":
        run_imaging(config, data_settings)
    elif task == "sweeps":
        directory = prepared_capture(CONFIG_PATH, config["rf"]["capture_dir"], "rf.capture_dir", data_settings)
        capture = Capture(directory, directory / POSE_FILENAME, config)
        for sweep, (start, end) in zip(capture.sweep_ids, capture.intervals):
            print(f"{sweep}\t{start}\t{end}")
    elif task == "evaluate":
        from .learning.evaluation import evaluate

        settings = config["evaluation"]
        directory = prepared_capture(CONFIG_PATH, settings["capture_dir"], "evaluation.capture_dir", data_settings)
        tolerance = settings["tolerance_m"]
        if type(tolerance) not in (int, float) or not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("评估容差必须为正")
        rf = configured_path(CONFIG_PATH, settings["rf_file"], "evaluation.rf_file")
        lidar = directory / LIDAR_FILENAME
        if settings["lidar_file"] is not None:
            lidar = configured_path(CONFIG_PATH, settings["lidar_file"], "evaluation.lidar_file")
        evaluate(SimpleNamespace(
            output_file=rf, poses=directory / POSE_FILENAME, lidar=lidar, tolerance_m=tolerance,
            sweep=settings["sweep"],
        ), config)
    elif task == "train_material":
        run_material(task, config["material_training"], data_settings)
    elif task == "classify_material":
        run_material(task, config["material_classification"], data_settings)
    else:
        raise ValueError("task 须为 reconstruct、sweeps、evaluate、train_material 或 classify_material")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, OverflowError, csv.Error, yaml.YAMLError) as error:
        raise SystemExit(f"preparation 运行失败：{error}") from error
