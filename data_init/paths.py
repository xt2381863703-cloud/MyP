from pathlib import Path

import yaml


CONFIG_PATH = Path(__file__).resolve().with_name("config.yaml")


def read_capture_settings():
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{CONFIG_PATH} 须为映射")
    for key in ("input_dir", "output_dir"):
        value = config.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{CONFIG_PATH} 的 {key} 须为非空路径")
    config["input_dir"] = (CONFIG_PATH.parent / Path(config["input_dir"]).expanduser()).resolve()
    config["output_dir"] = Path(config["output_dir"].lstrip("/"))
    return config


def find_captures(input_dir):
    if (input_dir / "radar_frames.csv").is_file():
        return [input_dir]
    captures = sorted(path for path in input_dir.iterdir() if (path / "radar_frames.csv").is_file())
    if not captures:
        raise ValueError(f"{input_dir} 下没有包含 radar_frames.csv 的采集目录")
    return captures


def capture_output_dir(capture, output_dir):
    capture_root = capture.resolve()
    output_root = (capture_root / output_dir).resolve()
    if capture_root not in output_root.parents:
        raise ValueError(f"output_dir 必须是采集目录 {capture_root} 的子目录")
    return output_root
