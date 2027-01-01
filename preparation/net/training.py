from pathlib import Path

import numpy as np
import torch

from ..io.output import new_output
from ..learning.lidar import boundary_pairs, lidar_depth
from ..radar.capture import Capture, signature
from ..radar.imaging import Imager, radar_grid
from ..radar.scattering import SCATTER_FEATURES
from .enhancement import EchoEnhancer
from .supervision import geometry_loss, registration_support


def sample_geometry(sample, config, device, correction=0.0):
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
        amplitude = imager.image(imager.prepare(imager.echo), range(size), imager.elevation[::3], imager.ranges[::2])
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
            output = imager.image(imager.prepare(imager.echo), azimuths, imager.elevation[::3], imager.ranges[::2])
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


def train(args, config):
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
                measured = imager.prepare(imager.echo)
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
                image = imager.image(imager.prepare(echo), azimuths)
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
