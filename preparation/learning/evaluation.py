import json

import numpy as np

from ..pose.geometry import PoseTrack
from .supervision import image_metrics, lidar_depth


def evaluate(args, config):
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
