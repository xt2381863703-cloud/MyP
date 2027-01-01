import json
from contextlib import ExitStack
from zipfile import ZipFile

import numpy as np
import torch

from data_init.radar_hardware import motor_correction

from ..io.output import new_outputs
from ..io.rf import write_arrays
from .capture import signature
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


def write_png(stream, data):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    image = ax.pcolormesh(
        np.rad2deg(data["azimuth_rad"]), data["range_m"], data["rf_amplitude"].max(axis=1).T, shading="auto",
    )
    ax.set(xlabel="Azimuth (deg)", ylabel="Range (m)")
    fig.colorbar(image, ax=ax, label="RF amplitude")
    fig.savefig(stream, format="png", dpi=150)


@torch.inference_mode()
def reconstruct(args, config, capture):
    model = None
    correction = args.motor_angle_correction_deg
    sweeps = list(args.png_outputs)
    if args.checkpoint:
        from ..net.enhancement import EchoEnhancer

        ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
        if ckpt.get("format") != 2 or ckpt.get("radar") != signature(capture) or ckpt.get("features") != list(SCATTER_FEATURES):
            raise ValueError("检查点与当前的雷达波形、通道或散射特征版本不匹配")
        correction = motor_correction(float(ckpt.get("motor_angle_correction_deg", 0)))
        model = EchoEnhancer(capture.ntx * capture.nrx).to(args.device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        material_conditioning = ckpt["material_conditioning"]
        scattering_profile = _scattering_profile(config, capture, correction)
        sweeps = capture.sweep_ids

    paths = [path for path in (args.output, args.echo_output, *args.png_outputs.values()) if path is not None]
    with new_outputs(paths) as streams, ExitStack() as archives:
        outputs = dict(zip(paths, streams))
        rf = archives.enter_context(ZipFile(outputs[args.output], "w")) if args.output else None
        echoes = archives.enter_context(ZipFile(outputs[args.echo_output], "w")) if args.echo_output else None
        for archive in (rf, echoes):
            if archive is not None:
                write_arrays(archive, {"sweep_ids": sweeps})

        for index in sweeps:
            sweep = capture.sweep(index, correction)
            imager = Imager(config, sweep, args.device)
            measured = imager.spectrum(imager.echo)
            azimuths = range(len(imager.azimuth))
            data = radar_grid(imager, sweep)
            if model is not None:
                material = imager.scattering(measured, config["material"])
                conditioning = material.conditioning if material_conditioning else torch.zeros_like(material.conditioning)
                echo, _ = model(imager.echo, conditioning)
                if args.include_baseline:
                    data["baseline_rf_amplitude"] = imager.image(measured, azimuths).cpu().numpy()
                measured = imager.spectrum(echo)
                data.update({
                    "scattering_profile": scattering_profile,
                    "motor_angle_correction_deg": correction,
                    "scattering_xyz_world_m": material.points.cpu().numpy() @ sweep.rotation_world.T + sweep.origin_world,
                    "scattering_normal_world": material.normals.cpu().numpy() @ sweep.rotation_world.T,
                    "scattering_relative_amplitude": material.relative_amplitude.cpu().numpy(),
                    "scattering_angular_spread_rad": material.angular_spread.cpu().numpy(),
                    "scattering_view_span_rad": material.view_span.cpu().numpy(),
                    "scattering_confidence": material.confidence.cpu().numpy(),
                })
                if echoes is not None:
                    write_arrays(echoes, {
                        "echo": echo.cpu().numpy().reshape(len(sweep.times), *capture.shape),
                        "frame_index": sweep.frame_indices, "timestamp_ns": sweep.times, "chirp_mid_ns": sweep.chirp_times,
                    }, sweep=index)
            data["rf_amplitude"] = imager.image(measured, azimuths).cpu().numpy()
            if rf is not None:
                write_arrays(rf, data, sweep=index)
            if index in args.png_outputs:
                write_png(outputs[args.png_outputs[index]], data)
    for path in paths:
        print(f"已写入 {path}")
