import csv
from dataclasses import dataclass
from decimal import Decimal

import numpy as np


POSE_COLUMNS = ("timestamp_ns", "x", "y", "z", "qx", "qy", "qz", "qw")


def timestamp_ns(value):
    ns = Decimal(value) * 1_000_000_000
    if not ns.is_finite() or ns != ns.to_integral_value():
        raise ValueError(f"无效时间戳 {value}")
    return int(ns)


def read_columns(path, names, converters):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(names):
            raise ValueError(f"{path} 须使用列 {names}")
        rows = [tuple(convert(row[name]) for name, convert in zip(names, converters)) for row in reader]
    if len(rows) < 2:
        raise ValueError(f"{path} 至少需要两条记录")
    return tuple(np.asarray(column) for column in zip(*rows))


def quaternion_matrix(quat):
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    if np.any(~np.isfinite(norm) | (norm < 1e-10)):
        raise ValueError("位姿包含无效四元数")
    x, y, z, w = np.moveaxis(quat / norm, -1, 0)
    return np.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w),
        2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w),
        2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y),
    ), axis=-1).reshape(quat.shape[:-1] + (3, 3))


def multiply_quaternions(left, right):
    xyz = left[3] * right[:3] + right[3] * left[:3] + np.cross(left[:3], right[:3])
    return np.r_[xyz, left[3] * right[3] - left[:3] @ right[:3]]


def yaw_matrix(angle):
    c, s = np.cos(angle), np.sin(angle)
    zero, one = np.zeros_like(c), np.ones_like(c)
    return np.stack((c, -s, zero, s, c, zero, zero, zero, one), axis=-1).reshape(angle.shape + (3, 3))


def axis_rotation(angle, axis):
    axis = axis / np.linalg.norm(axis)
    q = np.concatenate((np.sin(angle[..., None] / 2) * axis, np.cos(angle[..., None] / 2)), axis=-1)
    return quaternion_matrix(q)


@dataclass
class PoseTrack:
    times: np.ndarray
    positions: np.ndarray
    quaternions: np.ndarray
    max_gap_ns: int

    @classmethod
    def read(cls, path, max_gap_s):
        times, *values = read_columns(path, POSE_COLUMNS, (int,) + (float,) * 7)
        poses = np.column_stack(values)
        if np.any(np.diff(times) <= 0) or not np.isfinite(poses).all():
            raise ValueError(f"{path} 的位姿必须有限且时间严格递增")
        quaternion_matrix(poses[:, 3:])
        return cls(times, poses[:, :3], poses[:, 3:], round(max_gap_s * 1e9))

    def brackets(self, times):
        right = np.searchsorted(self.times, times, side="right").clip(1, len(self.times) - 1)
        left = right - 1
        first = self.times[left]
        gap = self.times[right] - first
        valid = (times >= first) & (times <= self.times[right]) & (gap <= self.max_gap_ns)
        return left, right, (times - first) / gap, valid

    def at(self, times):
        left, right, fraction, valid = self.brackets(times)
        if not np.all(valid):
            raise ValueError("位姿轨迹未覆盖请求时间，或位姿间隙超过配置上限")
        weight = fraction[..., None]
        position = (1 - weight) * self.positions[left] + weight * self.positions[right]
        q0, q1 = self.quaternions[left], self.quaternions[right]
        q0 = q0 / np.linalg.norm(q0, axis=-1, keepdims=True)
        q1 = q1 / np.linalg.norm(q1, axis=-1, keepdims=True)
        dot = np.sum(q0 * q1, axis=-1, keepdims=True)
        q1 = np.where(dot < 0, -q1, q1)
        theta = np.arccos(np.abs(dot).clip(0, 1))
        # Sinc ratios include the coincident-orientation limit.
        scale = np.sinc(theta / np.pi)
        rotation = quaternion_matrix(
            (1 - weight) * np.sinc((1 - weight) * theta / np.pi) / scale * q0
            + weight * np.sinc(weight * theta / np.pi) / scale * q1
        )
        return position, rotation
