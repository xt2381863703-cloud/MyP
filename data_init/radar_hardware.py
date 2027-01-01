import re
from pathlib import Path
from runpy import run_path

import numpy as np
import yaml


HARDWARE_CONFIG_DIR = Path(__file__).resolve().parents[1] / "config_hdu"
EXTRINSICS_NAME = "sensor_extrinsics.yaml"
C = 299_792_458.0


def validate_range_fft(grid, radar):
    max_range = C * radar["sample_rate_hz"] / (4 * radar["slope_hz_s"])
    if not 0 < grid["range_min_m"] < grid["range_max_m"] < max_range:
        raise ValueError(f"imaging 的距离范围须位于 (0, {max_range:.3f}) m 内")
    samples, fft_size = radar["adc_samples"], grid["fft_size"]
    if type(fft_size) is not int or fft_size < samples:
        raise ValueError(f"imaging.fft_size 必须是不小于 {samples} 的整数")


def motor_correction(value):
    if type(value) not in (int, float) or not np.isfinite(value) or abs(value) > 34:
        raise ValueError("电机角度修正须在 ±34 度内")
    return float(value)


def radar_processing_config(settings, hardware=None):
    if not isinstance(settings, dict):
        raise ValueError("radar 须为映射")
    if hardware is None:
        hardware = read_hardware_config()
    channels = len(hardware["tx_order"]) * len(hardware["rx_channels"])
    phase = np.asarray(settings.get("channel_phase_deg", np.zeros(channels)), dtype=np.float64)
    if phase.shape != (channels,) or not np.isfinite(phase).all():
        raise ValueError(f"radar.channel_phase_deg 须包含 {channels} 个有限相位值")
    pose_offset, pose_gap = settings["pose_time_offset_s"], settings["max_pose_gap_s"]
    if type(pose_gap) not in (int, float) or not np.isfinite(pose_gap) or pose_gap <= 0:
        raise ValueError("radar.max_pose_gap_s 必须为正数")
    if type(pose_offset) not in (int, float) or not np.isfinite(pose_offset):
        raise ValueError("radar.pose_time_offset_s 必须为有限值")
    return {**hardware, "channel_phase_deg": phase, "pose_time_offset_s": pose_offset, "max_pose_gap_s": pose_gap}


def read_hardware_config(directory=HARDWARE_CONFIG_DIR):
    hardware = run_path(str(directory / "iwr1843.py"))
    intrinsic_path = directory / "calibration" / "iwr1843_rotation_intrinsics.yaml"
    extrinsic_path = directory / "calibration" / EXTRINSICS_NAME
    intrinsic = yaml.safe_load(intrinsic_path.read_text(encoding="utf-8"))
    if (
        intrinsic["tx_order"] != hardware["TX_ORDER"] or intrinsic["rx_order"] != hardware["RX_CHANNELS"]
        or intrinsic["adc_samples_per_channel"] != hardware["ADC_SAMPLES"]
        or intrinsic["loops_per_frame"] != hardware["LOOPS_PER_FRAME"]
        or intrinsic["frame_bytes"] != hardware["FRAME_BYTES"]
    ):
        raise ValueError(f"{intrinsic_path} 的帧结构与 iwr1843.py 不匹配")
    samples, loops = hardware["ADC_SAMPLES"], hardware["LOOPS_PER_FRAME"]
    tx_order, rx_channels = hardware["TX_ORDER"], hardware["RX_CHANNELS"]
    waveform = [hardware[key] for key in ("START_FREQ", "FREQ_SLOPE", "SAMPLE_RATE", "CHIRP_PERIOD")]
    if (
        type(samples) is not int or samples < 4 or samples % 2
        or type(loops) is not int or loops < 1 or not tx_order or not rx_channels
        or hardware["FRAME_BYTES"] != 4 * loops * len(tx_order) * len(rx_channels) * samples
        or not np.isfinite(waveform).all() or min(waveform) <= 0
        or not np.isfinite(hardware["ADC_START_TIME"]) or hardware["ADC_START_TIME"] < 0
    ):
        raise ValueError(f"{directory / 'iwr1843.py'} 的波形或帧结构无效")

    expressions = intrinsic["iq_decode"]
    if not isinstance(expressions, list) or len(expressions) != 2:
        raise ValueError(f"{intrinsic_path} 的 iq_decode 须包含两路复数表达式")
    lanes = []
    for expression in expressions:
        match = re.fullmatch(r"w([0-3])\s*([+-])\s*1j\s*\*\s*w([0-3])", expression)
        if match is None:
            raise ValueError(f"{intrinsic_path} 的 iq_decode 表达式格式无效：{expression}")
        real, sign, imag = match.groups()
        lanes.append((int(real), int(imag), -1 if sign == "-" else 1))
    real_lanes, imag_lanes, imag_signs = zip(*lanes)
    if len(set(real_lanes + imag_lanes)) != 4:
        raise ValueError(f"{intrinsic_path} 的 iq_decode 须使用四个不同的 ADC 字")

    extrinsics = yaml.safe_load(extrinsic_path.read_text(encoding="utf-8"))
    rotation = extrinsics["iwr1843_rotation_model"]
    home, sign = rotation["home_motor_deg"], rotation["motor_to_rh_sign"]
    axis = np.asarray(rotation["axis_unit_base"], dtype=np.float64)
    if (
        rotation["parent"] != "base_coordinate" or not np.isfinite(home)
        or type(sign) is not int or sign not in (-1, 1)
        or axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-8
    ):
        raise ValueError(f"{extrinsic_path} 的雷达转轴或电机 HOME 标定无效")
    axis_frame, home_frame = rotation["axis_frame"], rotation["home_frame"]
    frames = {
        entry["child"]: entry for entry in extrinsics["extrinsics"]
        if entry["parent"] == rotation["parent"] and entry["child"] in (axis_frame, home_frame)
    }
    if axis_frame == home_frame or set(frames) != {axis_frame, home_frame}:
        raise ValueError(f"{extrinsic_path} 缺少独立的雷达转轴或 HOME 外参")
    axis_position = np.array([frames[axis_frame]["translation"][key] for key in "xyz"], dtype=np.float64)
    home_position = np.array([frames[home_frame]["translation"][key] for key in "xyz"], dtype=np.float64)
    home_orientation = np.array([frames[home_frame]["rotation"][key] for key in "xyzw"], dtype=np.float64)
    if (
        not np.isfinite(axis_position).all() or not np.isfinite(home_position).all()
        or not np.isfinite(home_orientation).all() or np.linalg.norm(home_orientation) < 1e-10
    ):
        raise ValueError(f"{extrinsic_path} 的雷达转轴平移或 HOME 位姿无效")

    tx_height = np.asarray(hardware["TX_HEIGHTS_ABOVE_ROOF_M"])[tx_order]
    rx_height = np.asarray(hardware["RX_HEIGHTS_ABOVE_ROOF_M"])[rx_channels]
    if not tx_height.size or not rx_height.size or not np.isfinite(tx_height).all() or not np.isfinite(rx_height).all():
        raise ValueError(f"{directory / 'iwr1843.py'} 的有效 Tx/Rx 阵元高度无效")
    # The radar extrinsic origin is the mean midpoint of the active Tx/Rx pairs.
    phase_centre = (tx_height.mean() + rx_height.mean()) / 2
    return {
        "tx_order": tx_order, "rx_channels": rx_channels,
        "adc_samples": samples, "loops": loops,
        "frame_bytes": hardware["FRAME_BYTES"], "start_hz": hardware["START_FREQ"],
        "slope_hz_s": hardware["FREQ_SLOPE"], "sample_rate_hz": hardware["SAMPLE_RATE"],
        "adc_start_s": hardware["ADC_START_TIME"], "chirp_period_s": hardware["CHIRP_PERIOD"],
        "motor_home_deg": home, "motor_sign": sign,
        "axis_body_m": axis_position, "axis_unit_body": axis,
        "home_offset_m": home_position - axis_position, "home_orientation_xyzw": home_orientation,
        "tx_z_m": tx_height - phase_centre, "rx_z_m": rx_height - phase_centre,
        "real_lanes": real_lanes, "imag_lanes": imag_lanes, "imag_signs": np.asarray(imag_signs, dtype=np.float32),
    }


def unpack_adc(words, shape, hardware):
    samples = shape[-1]
    pairs = words.reshape(len(words), *shape[:-1], samples // 2, 4).astype(np.float32)
    real = pairs[..., hardware["real_lanes"]]
    imag = pairs[..., hardware["imag_lanes"]] * hardware["imag_signs"]
    return ((real + 1j * imag) / 32768).reshape(len(words), *shape)
