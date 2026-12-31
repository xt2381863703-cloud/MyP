import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .radar.capture import Capture, read_config
from .learning.enhancement import EchoEnhancer
from .pose.geometry import PoseTrack
from .radar.imaging import Imager, SCATTER_FEATURES
from .io.output import new_output, new_outputs


CONFIG_PATH = Path(__file__).with_name("config.yaml")


def signature(capture):
    return {
        **{key: capture.radar[key] for key in (
            "tx_order", "rx_channels", "adc_samples", "start_hz", "slope_hz_s", "sample_rate_hz", "adc_start_s",
        )},
        "loops": capture.timeline.loops, "chirp_period_s": capture.timeline.chirp_period_s,
    }


def radar_grid(imager, sweep):
    return {
        "azimuth_rad": imager.azimuth.cpu().numpy(),
        "elevation_rad": imager.elevation.cpu().numpy(),
        "range_m": imager.ranges.cpu().numpy(),
        "origin_world_m": sweep.origin_world,
        "rotation_world_from_grid": sweep.rotation_world,
        "sweep_interval_ns": sweep.interval,
    }


def sample_geometry(sample, config, device, correction=0.0):
    from .learning.supervision import lidar_depth

    directory, poses, lidar, index = sample
    capture = Capture(Path(directory), Path(poses), config)
    sweep = capture.sweep(int(index), correction)
    imager = Imager(config, sweep, device)
    grid = radar_grid(imager, sweep)
    target = lidar_depth(
        Path(lidar), capture.poses, grid["sweep_interval_ns"], grid["origin_world_m"],
        grid["rotation_world_from_grid"], grid["azimuth_rad"], grid["elevation_rad"], grid["range_m"],
    )
    return capture, imager, target


@torch.no_grad()
def fit_motor_angle(samples, config, device):
    from .learning.supervision import registration_support

    if len({(Path(sample[0]).resolve(), int(sample[3])) for sample in samples}) < 2:
        raise ValueError("电机角度拟合需要至少两个不同的训练转圈")
    size = config["imaging"]["azimuth_bins"]
    if size < 60:
        raise ValueError("电机角度拟合需要至少 60 个方位格点")
    step = 360 / size
    shifts = np.arange(-int(34 / step), int(34 / step) + 1)
    profiles = []
    cases = []
    for sample in samples:
        capture, imager, target = sample_geometry(sample, config, device)
        if not np.isfinite(target[:, ::3]).any():
            continue
        amplitude = imager.image(imager.spectrum(imager.echo), range(size), imager.elevation[::3], imager.ranges[::2])
        amplitude = amplitude.cpu().numpy()
        ranges = imager.ranges[::2].cpu().numpy()
        profiles.append([
            registration_support(np.roll(amplitude, shift, axis=0), target[:, ::3], ranges) for shift in shifts
        ])
        cases.append((capture, int(sample[3]), target))
    if len(profiles) < 2:
        raise ValueError("电机角度拟合至少需要两个具备有效激光几何的训练转圈")
    profiles = np.asarray(profiles)
    zero = len(shifts) // 2
    average = profiles.mean(axis=0)
    top = np.argsort(-average).tolist()
    # Rolling the nominal image proposes a few candidates. The actual decision uses
    # newly compensated antenna positions and phases from the original ADC samples.
    centers = []
    for item in top:
        if item != zero and all(abs(item - previous) > 2 for previous in centers):
            centers.append(item)
        if len(centers) == 2:
            break
    candidates = sorted({0.0, *(-config["radar"]["motor_sign"] * float(shifts[item]) * step for item in centers)})
    verified = []
    for correction in candidates:
        values = []
        for capture, sweep_index, target in cases:
            imager = Imager(config, capture.sweep(sweep_index, correction), device)
            azimuths = list(range(0, size, 3))
            selected = target[azimuths, ::3]
            if not np.isfinite(selected).any():
                continue
            output = imager.image(imager.spectrum(imager.echo), azimuths, imager.elevation[::3], imager.ranges[::2])
            values.append(registration_support(output.cpu().numpy(), selected, imager.ranges[::2].cpu().numpy()))
        if len(values) >= 2:
            verified.append((correction, np.array(values)))
            print(f"训练数据电机角拟合 correction_deg={correction:.2f} support={np.mean(values):.5f}", flush=True)
    baseline = next((values for angle, values in verified if angle == 0), None)
    if baseline is None:
        raise ValueError("电机角度拟合需要有效的零偏移基线")
    best, values = max(verified, key=lambda result: result[1].mean())
    if values.mean() < baseline.mean() + 0.02 or np.count_nonzero(values > baseline) * 2 <= len(baseline):
        return 0.0
    return best


@torch.inference_mode()
def reconstruct(args, config):
    capture = Capture(args.capture, args.poses, config)
    ckpt = None
    correction = args.motor_angle_correction_deg or 0.0
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
        if ckpt.get("format") != 2 or ckpt.get("radar") != signature(capture) or ckpt.get("features") != list(SCATTER_FEATURES):
            raise ValueError("检查点与当前的雷达波形、通道或散射特征版本不匹配")
        correction = float(ckpt.get("motor_angle_correction_deg", 0))
        if not np.isfinite(correction) or abs(correction) > 34:
            raise ValueError("检查点的电机角度修正无效")
        if args.motor_angle_correction_deg is not None and args.motor_angle_correction_deg != correction:
            raise ValueError("手动电机角度修正须与检查点保存的修正一致")
    sweep = capture.sweep(args.sweep, correction)
    imager = Imager(config, sweep, args.device)
    measured = imager.spectrum(imager.echo)
    material = imager.scattering(measured, config["material"])
    azimuths = range(len(imager.azimuth))
    echo = imager.echo
    data = radar_grid(imager, sweep)
    if ckpt is not None:
        model = EchoEnhancer(capture.ntx * capture.nrx).to(args.device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        conditioning = material.conditioning if ckpt["material_conditioning"] else torch.zeros_like(material.conditioning)
        echo, _ = model(imager.echo, conditioning)
        if args.include_baseline:
            data["baseline_rf_amplitude"] = imager.image(measured, azimuths).cpu().numpy()
        measured = imager.spectrum(echo)
    data["rf_amplitude"] = imager.image(measured, azimuths).cpu().numpy()
    data.update({
        "scattering_profile": json.dumps({
            **{key: config[key] for key in ("radar", "imaging", "material")},
            "capture_waveform": signature(capture),
            "motor_angle_correction_deg": correction, "echo_background": "mean_over_complete_rotations",
        }, sort_keys=True),
        "motor_angle_correction_deg": correction,
        "scattering_xyz_world_m": material.points.cpu().numpy() @ sweep.rotation_world.T + sweep.origin_world,
        "scattering_normal_world": material.normals.cpu().numpy() @ sweep.rotation_world.T,
        "scattering_relative_amplitude": material.relative_amplitude.cpu().numpy(),
        "scattering_angular_spread_rad": material.angular_spread.cpu().numpy(),
        "scattering_view_span_rad": material.view_span.cpu().numpy(),
        "scattering_confidence": material.confidence.cpu().numpy(),
    })
    paths = (args.output, args.echo_output) if args.echo_output else (args.output,)
    with new_outputs(paths) as streams:
        np.savez(streams[0], **data)
        if args.echo_output:
            np.savez(
                streams[1], echo=echo.cpu().numpy().reshape(len(sweep.times), *capture.shape),
                frame_index=sweep.frame_indices, timestamp_ns=sweep.times, chirp_mid_ns=sweep.chirp_times,
            )
    print(f"RF 网格 {data['rf_amplitude'].shape}，散射观测 {len(material.points)}，已写入 {args.output}")


def train(args, config):
    from .learning.supervision import boundary_pairs, geometry_loss

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    settings = config["training"]
    channels = len(config["radar"]["tx_order"]) * len(config["radar"]["rx_channels"])
    model = EchoEnhancer(channels).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    model.train()
    correction = fit_motor_angle(args.sample, config, args.device) if args.fit_motor_angle else (args.motor_angle_correction_deg or 0.0)
    print(f"训练使用电机角度修正 {correction:.2f}°", flush=True)
    waveform = None
    updates = 0
    for epoch in range(args.epochs):
        for sample in rng.permutation(len(args.sample)):
            capture_dir, _, _, index = args.sample[sample]
            capture, imager, target = sample_geometry(args.sample[sample], config, args.device, correction)
            current = signature(capture)
            if waveform is not None and waveform != current:
                raise ValueError("训练样本的雷达波形不一致")
            waveform = current
            usable = np.flatnonzero(np.isfinite(target).any(axis=1))
            if not len(usable):
                print(f"{capture_dir} 转圈 {index} 无有效激光监督，跳过", flush=True)
                continue
            edges, _ = boundary_pairs(target, 3 * config["imaging"]["range_step_m"])
            edges |= np.roll(edges, 1, axis=0)
            target = torch.as_tensor(target, device=args.device)
            edges = torch.as_tensor(edges, device=args.device)
            with torch.no_grad():
                measured = imager.spectrum(imager.echo)
                if args.geometry_only:
                    conditioning = measured.real.new_zeros((len(imager.echo), imager.samples, len(SCATTER_FEATURES)))
                else:
                    conditioning = imager.scattering(measured, config["material"]).conditioning
            for _ in range(args.steps_per_sweep):
                azimuths = sorted(rng.choice(usable, size=min(settings["azimuths_per_step"], len(usable)), replace=False).tolist())
                with torch.no_grad():
                    baseline = imager.image(measured, azimuths)
                optimizer.zero_grad(set_to_none=True)
                echo, gain = model(imager.echo, conditioning)
                image = imager.image(imager.spectrum(echo), azimuths)
                shape, rays = geometry_loss(
                    image, baseline, target[azimuths], edges[azimuths], imager.ranges, settings,
                )
                if shape is None:
                    print(f"{capture_dir} 转圈 {index} 本步无同时具备激光与雷达证据的射线，跳过", flush=True)
                    continue
                loss = shape + settings["echo_regularization"] * gain.square().mean()
                if not torch.isfinite(loss):
                    raise ValueError(f"{capture_dir} 转圈 {index} 出现非有限训练损失")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
                optimizer.step()
                updates += 1
                print(f"epoch={epoch + 1} step={updates} sweep={index} rays={rays} loss={loss.item():.5f}", flush=True)
    if not updates:
        raise ValueError("没有完成任何训练更新，未生成检查点")
    with new_output(args.output) as stream:
        torch.save({
            "format": 2, "radar": waveform, "features": list(SCATTER_FEATURES),
            "motor_angle_correction_deg": correction,
            "material_conditioning": not args.geometry_only, "model": model.state_dict(),
        }, stream)
    print(f"已保存完成 {updates} 次更新的模型到 {args.output}")


def evaluate(args, config):
    from .learning.supervision import image_metrics, lidar_depth

    poses = PoseTrack.read(args.poses, config["radar"]["max_pose_gap_s"])
    with np.load(args.output_file, allow_pickle=False) as source:
        target = lidar_depth(
            args.lidar, poses, source["sweep_interval_ns"], source["origin_world_m"],
            source["rotation_world_from_grid"], source["azimuth_rad"], source["elevation_rad"], source["range_m"],
        )
        keys = [key for key in ("baseline_rf_amplitude", "rf_amplitude") if key in source]
        results = {key: image_metrics(source[key], source["range_m"], target, args.tolerance_m) for key in keys}
    if not keys or not np.isfinite(target).any():
        raise ValueError("RF 文件或所选转圈没有可评估的激光重叠")
    print(json.dumps(results, indent=2, allow_nan=False))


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
        if args.echo_output and args.echo_output.resolve() == args.output.resolve():
            parser.error("RF 与回波必须使用不同的输出路径")
        for path in (args.output, args.echo_output):
            if path and path.exists():
                parser.error(f"输出已存在：{path}")
        reconstruct(args, config)
    elif args.command == "train":
        if min(args.epochs, args.steps_per_sweep) < 1 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
            parser.error("训练轮数、步数和学习率必须为正")
        if args.output.exists():
            parser.error(f"输出已存在：{args.output}")
        train(args, config)
    else:
        if not np.isfinite(args.tolerance_m) or args.tolerance_m <= 0:
            parser.error("评估容差必须为正数")
        evaluate(args, config)


if __name__ == "__main__":
    main()
