import json

import numpy as np

from ..io.rf import read_rf_sweep
from ..net.supervision import image_metrics, lidar_depth
from ..pose.geometry import PoseTrack


def evaluate(args, config):
    poses = PoseTrack.read(args.poses, config["radar"]["max_pose_gap_s"])
    source = read_rf_sweep(args.output_file, args.sweep)
    target = lidar_depth(
        args.lidar, poses, source["sweep_interval_ns"], source["origin_world_m"],
        source["rotation_world_from_grid"], source["azimuth_rad"], source["elevation_rad"], source["range_m"],
    )
    keys = [key for key in ("baseline_rf_amplitude", "rf_amplitude") if key in source]
    results = {key: image_metrics(source[key], source["range_m"], target, args.tolerance_m) for key in keys}
    if not keys or not np.isfinite(target).any():
        raise ValueError("RF 文件或所选转圈没有可评估的激光重叠")
    print(json.dumps(results, indent=2, allow_nan=False))
