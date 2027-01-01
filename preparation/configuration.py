from pathlib import Path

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
