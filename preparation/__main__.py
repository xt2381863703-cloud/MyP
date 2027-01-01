import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from data_init.paths import capture_output_dir, find_captures, read_capture_settings
from data_init.radar import RADAR_NAME

from .radar.capture import Capture, read_config


CONFIG_PATH = Path(__file__).with_name("config.yaml")
POSE_DEFAULTS = {
    "stationary_start_s": 0.0,
    "stationary_duration_s": 2.0,
    "imu_time_offset_s": 0.0,
    "motor_angle_correction_deg": 0.0,
}


def validate_motor_correction(correction):
    if correction is not None and (not np.isfinite(correction) or abs(correction) > 34):
        raise ValueError("电机角度修正须在 ±34 度内")


def validate_pose_timing(args):
    if (
        not np.isfinite([args.stationary_start_s, args.stationary_duration_s, args.imu_time_offset_s]).all()
        or args.stationary_start_s < 0 or args.stationary_duration_s < 0.5
    ):
        raise ValueError("静止段起点须非负且时长至少为 0.5 s，IMU 时差须为有限值")


def estimate_configured_poses(config_path):
    from .pose.motion import estimate_poses

    config = read_config(config_path)
    settings = config.get("pose_estimation", {})
    if settings.keys() - (POSE_DEFAULTS.keys() | {"imu_filename"}):
        raise ValueError(f"{config_path} 的 pose_estimation 只接受共享的 IMU 文件名、时序和电机角度设置")
    imu_filename = settings.get("imu_filename", "lidar_imu.npz")
    if not isinstance(imu_filename, str) or not imu_filename.strip() or Path(imu_filename).name != imu_filename:
        raise ValueError("pose_estimation.imu_filename 须为提取目录下的文件名")
    options = {key: settings.get(key, default) for key, default in POSE_DEFAULTS.items()}
    if any(type(value) not in (int, float) for value in options.values()):
        raise ValueError("pose_estimation 的时序和电机角度设置须为数值")
    options = {key: float(value) for key, value in options.items()}
    validate_pose_timing(argparse.Namespace(**options))
    validate_motor_correction(options["motor_angle_correction_deg"])

    data_settings = read_capture_settings()
    captures = find_captures(data_settings["input_dir"])
    jobs = []
    missing = []
    seen = set()
    for capture in captures:
        prepared = capture_output_dir(capture, data_settings["output_dir"])
        if not (prepared / RADAR_NAME).is_file():
            continue
        if prepared in seen:
            raise ValueError(f"多个采集目录共用输出目录 {prepared}")
        seen.add(prepared)
        args = argparse.Namespace(
            capture=prepared, imu=prepared / imu_filename, output=prepared / "poses.csv", **options,
        )
        if args.output.is_symlink() or (args.output.exists() and not args.output.is_file()):
            raise FileExistsError(f"输出路径已被占用：{args.output}")
        if args.output.is_file():
            print(f"已存在，跳过 {args.output}")
        elif args.imu.is_file():
            jobs.append(args)
        else:
            missing.append(str(args.imu))

    if not seen:
        raise FileNotFoundError("没有已提取的雷达产物，请先运行 /usr/bin/python3 -m data_init")
    for args in jobs:
        estimate_poses(args, config)
        print(f"位姿文件已写入 {args.output}")
    if missing:
        raise FileNotFoundError("缺少 IMU 文件：\n" + "\n".join(missing))


def main():
    parser = argparse.ArgumentParser(description="旋转毫米波三维 RF 成像，无参数时按配置估计位姿")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    commands = parser.add_subparsers(dest="command")
    motion = commands.add_parser("estimate-poses", help="用原始回波和 IMU 估计平台位姿")
    motion.add_argument("--capture", type=Path, required=True, help="data_init 产物目录或其采集父目录")
    motion.add_argument("--imu", type=Path, required=True)
    motion.add_argument("--output", type=Path, required=True)
    for key, default in POSE_DEFAULTS.items():
        motion.add_argument("--" + key.replace("_", "-"), type=float, default=default)
    index = commands.add_parser("sweeps", help="查看雷达、电机和位姿共同覆盖的整圈")
    generate = commands.add_parser("reconstruct", help="由雷达和平台位姿生成 RF 反射体")
    for command in (index, generate):
        command.add_argument("--capture", type=Path, required=True, help="data_init 产物目录或其采集父目录")
        command.add_argument("--poses", type=Path, required=True)
    generate.add_argument("--sweep", type=int, required=True)
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--checkpoint", type=Path)
    generate.add_argument("--echo-output", type=Path)
    generate.add_argument("--include-baseline", action="store_true")
    generate.add_argument("--motor-angle-correction-deg", type=float)
    learn = commands.add_parser("train", help="以激光几何训练回波增强网络")
    learn.add_argument("--sample", action="append", nargs=4, required=True, metavar=("CAPTURE", "POSES", "LIDAR", "SWEEP"))
    learn.add_argument("--output", type=Path, required=True)
    learn.add_argument("--epochs", type=int, default=1)
    learn.add_argument("--steps-per-sweep", type=int, default=4)
    learn.add_argument("--learning-rate", type=float, default=3e-4)
    learn.add_argument("--seed", type=int, default=17)
    learn.add_argument("--geometry-only", action="store_true")
    angular = learn.add_mutually_exclusive_group()
    angular.add_argument("--fit-motor-angle", action="store_true", help="仅用训练转圈拟合一个固定的电机角度修正")
    angular.add_argument("--motor-angle-correction-deg", type=float)
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    for command in (generate, learn):
        command.add_argument("--device", default=default_device)
    score = commands.add_parser("evaluate", help="用激光评估已保存的 RF 输出")
    score.add_argument("--output-file", type=Path, required=True)
    score.add_argument("--poses", type=Path, required=True)
    score.add_argument("--lidar", type=Path, required=True)
    score.add_argument("--tolerance-m", type=float, default=0.12)
    material_train = commands.add_parser("train-material", help="从带人工材质标签的 RF 散射观测训练分类器")
    material_train.add_argument("--sample", action="append", nargs=2, required=True, metavar=("RF", "LABELS"))
    material_train.add_argument("--output", type=Path, required=True)
    material_train.add_argument("--min-view-span-deg", type=float, default=2.0)
    material_train.add_argument("--min-confidence", type=float, default=0.15)
    material_classify = commands.add_parser("classify-material", help="从冻结的 RF 散射观测识别材质")
    material_classify.add_argument("--rf", type=Path, required=True)
    material_classify.add_argument("--model", type=Path, required=True)
    material_classify.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command is None:
        try:
            estimate_configured_poses(args.config)
        except (OSError, ValueError, KeyError, TypeError, OverflowError, yaml.YAMLError) as error:
            parser.exit(1, f"位姿估计失败：{error}\n")
        return
    try:
        validate_motor_correction(getattr(args, "motor_angle_correction_deg", None))
    except ValueError as error:
        parser.error(str(error))
    if args.command == "train-material":
        from .learning.material import train_material

        if not 0 < args.min_view_span_deg <= 180 or not 0 <= args.min_confidence <= 1:
            parser.error("材质观测覆盖角必须在 (0,180] 内，可信度须在 [0,1] 内")
        train_material(args.sample, args.output, np.deg2rad(args.min_view_span_deg), args.min_confidence)
        return
    if args.command == "classify-material":
        from .learning.material import classify_material

        classify_material(args.rf, args.model, args.output)
        return
    config = read_config(args.config)
    if args.command == "estimate-poses":
        from .pose.motion import estimate_poses

        try:
            validate_pose_timing(args)
        except ValueError as error:
            parser.error(str(error))
        if args.output.exists():
            parser.error(f"输出已存在：{args.output}")
        estimate_poses(args, config)
    elif args.command == "sweeps":
        capture = Capture(args.capture, args.poses, config)
        for sweep, (start, end) in zip(capture.sweep_ids, capture.intervals):
            print(f"{sweep}\t{start}\t{end}")
    elif args.command == "reconstruct":
        from .radar.reconstruction import reconstruct

        if args.echo_output and args.echo_output.resolve() == args.output.resolve():
            parser.error("RF 与回波必须使用不同的输出路径")
        for path in (args.output, args.echo_output):
            if path and path.exists():
                parser.error(f"输出已存在：{path}")
        reconstruct(args, config)
    elif args.command == "train":
        from .learning.training import train

        if min(args.epochs, args.steps_per_sweep) < 1 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
            parser.error("训练轮数、步数和学习率必须为正")
        if args.output.exists():
            parser.error(f"输出已存在：{args.output}")
        train(args, config)
    else:
        from .learning.evaluation import evaluate

        if not np.isfinite(args.tolerance_m) or args.tolerance_m <= 0:
            parser.error("评估容差必须为正数")
        evaluate(args, config)


if __name__ == "__main__":
    main()
