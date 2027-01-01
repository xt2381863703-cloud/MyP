"""Offline ROS1 conversion. The inference entry point has no dependency on this module."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional

import numpy as np

from preparation.pose.geometry import quaternion_matrix

from ..paths import IMU_FILENAME, LIDAR_FILENAME, read_yaml_mapping
from ..radar_hardware import EXTRINSICS_NAME, HARDWARE_CONFIG_DIR


EXTRINSICS = HARDWARE_CONFIG_DIR / "calibration" / EXTRINSICS_NAME
DEFAULT_LIDAR_MAX_INVALID_TIME_RATIO = 0.30
LIDAR_TOPIC = "/point_cloud_raw"
IMU_TOPIC = "/lidar_imu"
LIDAR_FRAME = "hesai_lidar"
SENSOR_EXPORTS = {"lidar": (LIDAR_TOPIC, LIDAR_FILENAME), "imu": (IMU_TOPIC, IMU_FILENAME)}


@dataclass(frozen=True)
class SensorTiming:
    camera_offset_ns: Optional[int]
    lidar_offset_ns: Optional[int]
    lidar_imu_delay_ns: Optional[int]
    camera_max_delta_ns: int
    lidar_max_invalid_time_ratio: float = DEFAULT_LIDAR_MAX_INVALID_TIME_RATIO

    @classmethod
    def read(cls, settings):
        def nanos(key, minimum=None):
            value = settings[key]
            if value is None and minimum is None:
                return None
            if type(value) not in (int, float) or not np.isfinite(value) or (minimum is not None and value < minimum):
                raise ValueError(f"timing.{key} 无效")
            return round(value * 1e9)

        delay = nanos("lidar_imu_delay_s")
        if delay is not None and delay < 0:
            raise ValueError("timing.lidar_imu_delay_s 必须非负")
        ratio = settings.get("lidar_max_invalid_time_ratio", DEFAULT_LIDAR_MAX_INVALID_TIME_RATIO)
        if type(ratio) not in (int, float) or not 0 <= ratio <= 1:
            raise ValueError("timing.lidar_max_invalid_time_ratio 必须为 [0, 1] 范围内的数值")
        return cls(
            nanos("camera_offset_s"), nanos("lidar_offset_s"), delay, nanos("camera_max_delta_s", 1e-9),
            ratio,
        )

    @property
    def imu_offset_ns(self):
        return (self.lidar_offset_ns or 0) - (self.lidar_imu_delay_ns or 0)


def extrinsic(path, child):
    data = read_yaml_mapping(path)
    entry = next((item for item in data["extrinsics"] if item["parent"] == "base_coordinate" and item["child"] == child), None)
    if entry is None:
        raise ValueError(f"{path} 缺少 base_coordinate → {child} 外参")
    translation = np.array([entry["translation"][axis] for axis in "xyz"])
    quaternion = np.array([entry["rotation"][axis] for axis in "xyzw"])
    return translation, quaternion


def lidar_points(msg):
    fields = {field.name: field for field in msg.fields}
    expected = {"x": (7, "f4"), "y": (7, "f4"), "z": (7, "f4"), "timestamp": (8, "f8")}
    if any(name not in fields or fields[name].datatype != kind or fields[name].count != 1 for name, (kind, _) in expected.items()):
        raise ValueError("点云需要 float32 的 XYZ 和 float64 的逐点 UNIX 秒时间戳 timestamp")
    endian = ">" if msg.is_bigendian else "<"
    dtype = np.dtype({
        "names": list(expected), "formats": [endian + encoding for _, encoding in expected.values()],
        "offsets": [fields[name].offset for name in expected], "itemsize": msg.point_step,
    })
    return np.ndarray((msg.height, msg.width), dtype=dtype, buffer=msg.data, strides=(msg.row_step, msg.point_step))


def valid_lidar_time_mask(timestamps, max_invalid_ratio=DEFAULT_LIDAR_MAX_INVALID_TIME_RATIO):
    valid = np.isfinite(timestamps) & (timestamps > 0)
    valid_count = np.count_nonzero(valid)
    if not valid_count:
        raise ValueError("点云扫描没有有效的逐点时间戳")
    invalid_count = valid.size - valid_count
    invalid_ratio = invalid_count / valid.size
    if invalid_ratio > max_invalid_ratio:
        raise ValueError(
            f"单帧点云无效时间戳比例 {invalid_ratio:.2%}（{invalid_count}/{valid.size}），"
            f"超过 {max_invalid_ratio:.2%}"
        )
    return valid


def lidar_array(msg, stride, max_invalid_ratio=DEFAULT_LIDAR_MAX_INVALID_TIME_RATIO):
    points = lidar_points(msg)
    valid_time = valid_lidar_time_mask(points["timestamp"], max_invalid_ratio)
    valid_time = valid_time[:, ::stride].reshape(-1)
    points = points[:, ::stride].reshape(-1)
    xyz = np.column_stack((points["x"], points["y"], points["z"]))
    time = points["timestamp"]
    valid = np.isfinite(xyz).all(axis=1) & valid_time
    header_s = msg.header.stamp.to_sec()
    if not np.any(valid) or not np.all(np.abs(time[valid] - header_s) < 1):
        raise ValueError("点云的逐点时间戳必须与 ROS 帧时间位于同一时钟，偏差小于 1 秒")
    return np.rint(time[valid] * 1e9).astype(np.int64), xyz[valid]


def export_lidar(bag, args, output, intervals=None):
    translation, quaternion = extrinsic(args.extrinsics, args.child_frame)
    rotation = quaternion_matrix(quaternion)
    times, points = [], []
    offset = args.timing.lidar_offset_ns or 0
    for _, msg, _ in bag.read_messages(topics=[args.topic]):
        if msg._type != "sensor_msgs/PointCloud2" or msg.header.frame_id != args.child_frame:
            raise ValueError(f"{args.topic} 必须是 frame_id={args.child_frame} 的 sensor_msgs/PointCloud2")
        stamp, xyz = lidar_array(msg, args.stride, args.timing.lidar_max_invalid_time_ratio)
        if intervals is not None:
            aligned = stamp + offset
            index = np.searchsorted(intervals[:, 0], aligned, side="right") - 1
            keep = (index >= 0) & (aligned < intervals[index, 1])
            stamp, xyz = stamp[keep], xyz[keep]
        if not len(stamp):
            continue
        times.append(stamp)
        points.append((xyz @ rotation.T + translation).astype(np.float32))
    if not times:
        raise ValueError(f"{args.topic} 中没有激光点云")
    times, points = np.concatenate(times), np.concatenate(points)
    order = np.argsort(times, kind="stable")
    source = times[order]
    np.savez(output, timestamp_ns=source + offset, source_timestamp_ns=source, xyz_body_m=points[order])
    return len(times)


def export_imu(bag, args, output):
    translation, quaternion = extrinsic(args.extrinsics, "jt128_imu")
    rotation = quaternion_matrix(quaternion)
    rows = []
    for _, msg, record_time in bag.read_messages(topics=[IMU_TOPIC]):
        if msg._type != "sensor_msgs/Imu" or msg.header.frame_id != LIDAR_FRAME:
            raise ValueError("/lidar_imu 须为 JT128 原始 sensor_msgs/Imu，frame_id 为 hesai_lidar")
        acceleration, angular = msg.linear_acceleration, msg.angular_velocity
        stamp = msg.header.stamp.to_nsec()
        values = [acceleration.x, acceleration.y, acceleration.z, angular.x, angular.y, angular.z]
        if stamp <= 0 or not np.isfinite(values).all():
            raise ValueError("/lidar_imu 包含无效时间戳或测量")
        rows.append((stamp, values, record_time.to_nsec()))
    if len(rows) < 2:
        raise ValueError("/lidar_imu 缺少原始加速度和陀螺仪记录")
    rows.sort(key=lambda row: row[0])
    stamps, values, records = zip(*rows)
    stamps = np.asarray(stamps, dtype=np.int64)
    values = np.asarray(values)
    duplicate = np.diff(stamps) == 0
    if np.any(duplicate & np.any(np.diff(values, axis=0) != 0, axis=1)):
        raise ValueError("/lidar_imu 同一时间戳存在不同的惯性测量")
    keep = np.r_[True, ~duplicate]
    raw_stamp = stamps[keep]
    np.savez(
        output, timestamp_ns=raw_stamp + args.timing.imu_offset_ns, source_timestamp_ns=raw_stamp,
        bag_timestamp_ns=np.asarray(records, dtype=np.int64)[keep],
        sensor_source="jt128_lidar_imu",
        timestamp_source="point_packet_tail",
        sample_delay_calibrated=args.timing.lidar_imu_delay_ns is not None,
        acceleration_body_m_s2=values[keep, :3] @ rotation.T * 9.80665,
        angular_velocity_body_rad_s=np.deg2rad(values[keep, 3:] @ rotation.T),
        imu_origin_body_m=translation,
    )
    return int(keep.sum())


def export_sensor(task, bag, output, timing, extrinsics=EXTRINSICS, *, intervals=None, lidar=None):
    args = SimpleNamespace(timing=timing, extrinsics=extrinsics)
    if task == "imu":
        return export_imu(bag, args, output)
    if lidar is None:
        lidar = {"topic": LIDAR_TOPIC, "child_frame": LIDAR_FRAME, "stride": 8}
    args.topic, args.child_frame, args.stride = lidar["topic"], lidar["child_frame"], lidar["stride"]
    if type(args.stride) is not int or args.stride < 1:
        raise ValueError("lidar.stride 须为正整数")
    return export_lidar(bag, args, output, intervals)
