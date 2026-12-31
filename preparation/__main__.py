import argparse
from pathlib import Path

import numpy as np
import torch

from .radar.capture import Capture, read_config


CONFIG_PATH = Path(__file__).with_name("config.yaml")


def main():
    parser = argparse.ArgumentParser(description="旋转毫米波原始回波增强与三维 RF 成像")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    commands = parser.add_subparsers(dest="command", required=True)
    motion = commands.add_parser("estimate-poses", help="用原始回波和独立 IMU 估计平台位姿")
    motion.add_argument("--capture", type=Path, required=True, help="data_init 产物目录或其采集父目录")
    motion.add_argument("--imu", type=Path, required=True)
    motion.add_argument("--output", type=Path, required=True)
    motion.add_argument("--translation", choices=("planar", "spatial"), required=True)
    motion.add_argument("--stationary-start-s", type=float, default=0.0)
    motion.add_argument("--stationary-duration-s", type=float, default=2.0)
    motion.add_argument("--imu-time-offset-s", type=float, default=0.0)
    motion.add_argument("--motor-angle-correction-deg", type=float, default=0.0)
    index = commands.add_parser("sweeps", help="查看雷达、电机和位姿共同覆盖的整圈")
    generate = commands.add_parser("reconstruct", help="由雷达和独立位姿生成 RF 反射体")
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
    correction = getattr(args, "motor_angle_correction_deg", None)
    if correction is not None and (not np.isfinite(correction) or abs(correction) > 34):
        parser.error("--motor-angle-correction-deg 必须在 ±34 度内")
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

        if (
            not np.isfinite([args.stationary_start_s, args.stationary_duration_s, args.imu_time_offset_s]).all()
            or args.stationary_start_s < 0 or args.stationary_duration_s < 0.5
        ):
            parser.error("静止段起点须非负且时长至少为 0.5 s，IMU 时差须为有限值")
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
