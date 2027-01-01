from pathlib import Path

import numpy as np

from data_init.paths import read_yaml_mapping
from data_init.radar_hardware import radar_processing_config, validate_range_fft

CONFIG_PATH = Path(__file__).resolve().with_name("config.yaml")
PNG_DIR = CONFIG_PATH.parents[1] / "outputs" / "preparation"
CHECKPOINT_FILENAME = "enhancer.pt"


def pre_output(capture, filename, suffix):
    if not isinstance(filename, str) or Path(filename).name != filename or Path(filename).suffix != suffix:
        raise ValueError(f"输出文件名须以 {suffix} 结尾，并存放在采集的 pre_output 中")
    return capture / "pre_output" / filename


def processing_device(value):
    import torch

    if value is None:
        return "cuda" if torch.cuda.is_available() else "cpu"
    if not isinstance(value, str) or not value.strip():
        raise ValueError("device 须为 null 或有效的 PyTorch 设备名")
    return torch.device(value)


def read_config(path, data_settings):
    config = read_yaml_mapping(path)
    grid, material = config["imaging"], config["material"]
    if not isinstance(grid, dict) or not isinstance(material, dict):
        raise ValueError(f"{path} 的 imaging 和 material 须为映射")
    config["radar"] = radar = radar_processing_config(data_settings["radar"])
    validate_range_fft(grid, radar)
    if not (0 < grid["range_step_m"] <= grid["range_max_m"] - grid["range_min_m"]):
        raise ValueError("range_step_m 超出距离网格范围")
    if not (0 < grid["beam_half_width_deg"] < 90 and 0 < grid["elevation_limit_deg"] < 90):
        raise ValueError("方位波束和俯仰半角必须小于 90 度")
    counts = [grid[key] for key in ("azimuth_bins", "elevation_bins", "frame_stride")]
    counts.append(grid.get("elevation_block_bins", 16))
    counts += [material[key] for key in ("azimuth_stride", "elevation_stride", "range_stride", "peaks_per_ray")]
    if (
        any(type(value) is not int or value < 1 for value in counts)
        or min(grid["azimuth_bins"], grid["elevation_bins"]) < 2
    ):
        raise ValueError("网格、FFT 和抽样参数无效")
    if not (0 <= material["min_coherence"] <= 1 and 0 < material["min_view_span_deg"] <= 180):
        raise ValueError("散射特征的相干度或视角覆盖阈值无效")
    if not np.isfinite(material["min_peak_to_background"]) or material["min_peak_to_background"] < 1:
        raise ValueError("散射峰背景比须为至少 1 的有限值")
    return config
