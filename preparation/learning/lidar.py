"""LiDAR depth grids and RF evaluation geometry."""

import numpy as np


def lidar_depth(path, poses, interval, origin, rotation, azimuth, elevation, ranges):
    with np.load(path, allow_pickle=False) as source:
        times = source["timestamp_ns"]
        xyz = source["xyz_body_m"]
    if times.ndim != 1 or xyz.shape != (len(times), 3) or np.any(np.diff(times) < 0):
        raise ValueError(f"{path} 的点云和按时间排序的逐点时间戳不匹配")
    lo, hi = np.searchsorted(times, interval)
    times, xyz = times[lo:hi], xyz[lo:hi]
    *_, covered = poses.brackets(times)
    valid = covered & np.isfinite(xyz).all(axis=1)
    position, orientation = poses.at(times[valid])
    world = (orientation @ xyz[valid, :, None])[..., 0] + position
    x, y, z = ((world - origin) @ rotation).T
    distance = np.sqrt(x*x + y*y + z*z)
    pitch = np.arctan2(z, np.hypot(x, y))
    elevation_step = elevation[1] - elevation[0]
    az_bin = np.rint(np.arctan2(x, y) * len(azimuth) / (2 * np.pi)).astype(int) % len(azimuth)
    el_bin = np.rint((pitch - elevation[0]) / elevation_step).astype(int)
    visible = (el_bin >= 0) & (el_bin < len(elevation)) & (distance > 0.05)
    depth = np.full((len(azimuth), len(elevation)), np.inf, dtype=np.float32)
    np.minimum.at(depth, (az_bin[visible], el_bin[visible]), distance[visible])
    depth[(depth < ranges[0]) | (depth > ranges[-1])] = np.nan
    return depth


def boundary_pairs(target, threshold):
    right = np.roll(target, -1, axis=0)
    valid = np.isfinite(target) & np.isfinite(right)
    difference = np.zeros_like(target)
    np.subtract(right, target, out=difference, where=valid)
    return valid & (np.abs(difference) >= threshold), difference


def image_metrics(amplitude, ranges, target, tolerance):
    peak = amplitude.argmax(axis=-1)
    prediction = ranges[peak]
    detected = amplitude.max(axis=-1) > 0
    valid = np.isfinite(target)
    matched = valid & detected
    error = np.abs(prediction[matched] - target[matched])
    edges, difference = boundary_pairs(target, 2 * tolerance)
    predicted_jump = np.roll(prediction, -1, axis=0) - prediction
    accurate = matched & (np.abs(prediction - target) <= tolerance)
    separated = (
        edges & accurate & np.roll(accurate, -1, axis=0)
        & (predicted_jump * difference > 0) & (np.abs(predicted_jump) >= np.abs(difference) / 2)
    )
    return {
        "lidar_rays": int(valid.sum()),
        "rays_with_nonzero_rf": int(matched.sum()),
        "depth_mae_m": float(error.mean()) if len(error) else None,
        "depth_within_tolerance_fraction": float(accurate.sum() / valid.sum()) if valid.any() else None,
        "early_peak_fraction": float(np.count_nonzero(matched & (prediction < target - tolerance)) / valid.sum()) if valid.any() else None,
        "lidar_azimuth_edge_pairs": int(edges.sum()),
        "resolved_azimuth_edge_pair_fraction": float(separated.sum() / edges.sum()) if edges.any() else None,
    }
