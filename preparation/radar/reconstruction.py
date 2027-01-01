import json

import numpy as np
import torch

from ..io.output import new_outputs
from ..learning.enhancement import EchoEnhancer
from .capture import Capture, signature
from .imaging import Imager, SCATTER_FEATURES, radar_grid


def _scattering_profile(config, capture, correction):
    radar = {
        key: value.tolist() if isinstance(value, (np.ndarray, np.generic)) else value
        for key, value in config["radar"].items()
    }
    return json.dumps({
        "radar": radar, "imaging": config["imaging"], "material": config["material"],
        "capture_waveform": signature(capture),
        "motor_angle_correction_deg": correction, "echo_background": "mean_per_complete_rotation",
    }, sort_keys=True)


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
        "scattering_profile": _scattering_profile(config, capture, correction),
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
