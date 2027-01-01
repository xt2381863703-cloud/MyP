import numpy as np


def _sweep_prefix(sweep):
    return f"sweeps/{sweep}/"


def write_arrays(archive, data, sweep=None):
    prefix = "" if sweep is None else _sweep_prefix(sweep)
    for key, value in data.items():
        with archive.open(f"{prefix}{key}.npy", "w", force_zip64=True) as member:
            np.save(member, value, allow_pickle=False)


def read_rf_sweep(path, sweep):
    with np.load(path, allow_pickle=False) as source:
        if "sweep_ids" not in source:
            raise ValueError(f"{path} 缺少 sweep_ids，请使用当前成像生成的多圈 rf.npz")
        sweep_ids = source["sweep_ids"]
        if type(sweep) is not int or sweep not in sweep_ids:
            raise ValueError(f"{path} 须指定文件包含的 sweep，可用圈号为 {sweep_ids.tolist()}")
        prefix = _sweep_prefix(sweep)
        return {key[len(prefix):]: source[key] for key in source.files if key.startswith(prefix)}
