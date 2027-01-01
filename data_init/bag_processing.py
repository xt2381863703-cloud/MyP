import json
from bisect import bisect_left, bisect_right
from collections import Counter
from itertools import accumulate
from typing import NamedTuple, Optional

import rosbag

from .radar import RADAR_NAME
from .ros_export import (
    DEFAULT_LIDAR_MAX_INVALID_TIME_RATIO, IMU_TOPIC, LIDAR_TOPIC, lidar_points, valid_lidar_time_mask,
)


IMU_TYPE = "sensor_msgs/Imu"
ALIGNMENT_FORMAT = 3
BAG_NAME = "preparation_data.bag"
INDEX_NAME = "preparation_alignment.jsonl"


class SensorMessage(NamedTuple):
    message_index: int
    timestamp_ns: int
    source_timestamp_ns: int
    header_timestamp_ns: Optional[int]
    bag_timestamp_ns: int
    scan_end_ns: Optional[int]


def topic_policy(topic, msg_type, timing):
    if topic == LIDAR_TOPIC and msg_type == "sensor_msgs/PointCloud2":
        return "scan_overlap", "point_timestamp", timing.lidar_offset_ns or 0
    if topic == "/scan" and msg_type == "sensor_msgs/LaserScan":
        return "lidar_scan_nearest", "header_stamp", timing.lidar_offset_ns or 0
    if msg_type == IMU_TYPE:
        if topic == IMU_TOPIC or topic.startswith(IMU_TOPIC + "/"):
            return "imu_interval", "lidar_packet_tail_proxy", timing.imu_offset_ns
        return "imu_interval", "header_stamp", 0
    if topic.startswith("/camera/"):
        return "camera_nearest", "header_stamp", timing.camera_offset_ns or 0
    return "nearest", "header_or_bag_time", 0


def scan_times(msg, header_time, max_invalid_ratio=DEFAULT_LIDAR_MAX_INVALID_TIME_RATIO):
    times = lidar_points(msg)["timestamp"]
    valid = valid_lidar_time_mask(times, max_invalid_ratio)
    start = round(float(times[valid].min()) * 1e9)
    end = round(float(times[valid].max()) * 1e9)
    if max(abs(start - header_time), abs(end - header_time)) >= 1_000_000_000:
        raise ValueError("/point_cloud_raw 的逐点时间与消息头时钟不一致")
    return start, end


def extract_bag(source, destination, excluded_topics, ranges, timing):
    starts, ends = map(list, zip(*ranges))
    missing_headers = Counter()

    def overlaps(first, last):
        index = bisect_right(starts, last) - 1
        return index >= 0 and ends[index] >= first

    with rosbag.Bag(str(source)) as bag:
        available = bag.get_type_and_topic_info().topics
        topics = sorted(set(available).difference(excluded_topics or ()))
        policies = {topic: topic_policy(topic, available[topic].msg_type, timing) for topic in topics}
        messages = {topic: [] for topic in topics}

        with rosbag.Bag(str(destination), "w") as extracted:
            records = bag.read_messages(topics=topics, raw=True, return_connection_header=True) if topics else ()
            for topic, raw, record_time, connection in records:
                mode, _, offset = policies[topic]
                message_class = raw[4]
                bag_timestamp_ns = record_time.to_nsec()
                msg = message_class().deserialize(raw[1]) if message_class._has_header else None
                header = (msg.header.stamp.to_nsec() or None) if msg is not None else None
                scan_end = None
                if mode == "nearest":
                    raw_stamp = header if header is not None else bag_timestamp_ns
                    if header is None:
                        missing_headers[topic] += 1
                elif header is None:
                    raise ValueError(f"{topic} 缺少有效的 header.stamp")
                elif mode == "scan_overlap":
                    raw_stamp, raw_end = scan_times(msg, header, timing.lidar_max_invalid_time_ratio)
                    scan_end = raw_end + offset
                else:
                    raw_stamp = header
                timestamp = raw_stamp + offset

                if mode == "scan_overlap":
                    keep = overlaps(timestamp, scan_end)
                elif mode == "imu_interval":
                    keep = timestamp <= ends[-1]
                elif mode == "camera_nearest":
                    keep = overlaps(timestamp - timing.camera_max_delta_ns, timestamp + timing.camera_max_delta_ns)
                else:
                    keep = overlaps(timestamp, timestamp)
                if keep:
                    samples = messages[topic]
                    samples.append(SensorMessage(len(samples), timestamp, raw_stamp, header, bag_timestamp_ns, scan_end))
                    extracted.write(topic, raw, record_time, raw=True, connection_header=connection)

    for samples in messages.values():
        samples.sort(key=lambda sample: sample.timestamp_ns)
    for topic, count in sorted(missing_headers.items()):
        print(f"{source}  {topic} 缺少有效 header.stamp 的消息 {count} 条，使用原始 bag 记录时间")
    return messages, policies


def nearest_messages(samples, stamps, timestamp_ns, n, before, after):
    if not stamps:
        return []
    center = bisect_left(stamps, timestamp_ns)
    if center == len(stamps) or (
        center > 0 and timestamp_ns - stamps[center - 1] <= stamps[center] - timestamp_ns
    ):
        center -= 1
    start = max(0, center - before)
    end = center + after + 1
    if n % 2:
        return samples[start:end]
    return samples[start:center] + samples[center + 1:end]


def write_alignment(path, timeline, rows, files, messages, policies, n, timing):
    stamps = {topic: [sample.timestamp_ns for sample in samples] for topic, samples in messages.items()}
    scan_ends = {
        topic: list(accumulate((sample.scan_end_ns for sample in samples), max))
        for topic, samples in messages.items() if policies[topic][0] == "scan_overlap"
    }
    metadata = {
        "format": ALIGNMENT_FORMAT,
        "radar_bin": RADAR_NAME,
        "source_radar_bin": str(timeline.binary),
        "radar_frame_bytes": timeline.frame_bytes,
        "radar_frame_count": len(rows),
        "radar_timestamp_source": "estimated_adc_mid",
        "motor_angle_reference": timeline.angle_reference,
        "sensor_bag": BAG_NAME,
        "files": files,
        "n": n,
        "camera_max_delta_ns": timing.camera_max_delta_ns,
        "camera_offset_ns": timing.camera_offset_ns,
        "lidar_offset_ns": timing.lidar_offset_ns,
        "lidar_imu_delay_ns": timing.lidar_imu_delay_ns,
        "topics": {
            topic: {"mode": mode, "timestamp_source": source, "applied_offset_ns": offset}
            for topic, (mode, source, offset) in policies.items()
        },
        "message_fields": SensorMessage._fields,
        "message_index_base": 0,
        "message_index_order": "per_topic_in_sensor_bag",
        "sweeps": timeline.intervals.tolist(),
    }
    motor_angles = timeline.motor.angles_at(timeline.mids[rows])
    previous_sweep = -1
    lower_ns = None
    with path.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(metadata) + "\n")
        for index, (raw_row, motor_angle) in enumerate(zip(rows.tolist(), motor_angles.tolist())):
            sweep = int(timeline.sweep_ids[raw_row])
            sweep_start = int(timeline.intervals[sweep, 0])
            if previous_sweep < 0 or (sweep != previous_sweep and sweep_start != timeline.intervals[previous_sweep, 1]):
                lower_ns = sweep_start
            timestamp = int(timeline.mids[raw_row])
            before = n // 2 if index > 0 else 0
            after = n // 2 if index + 1 < len(rows) else 0
            aligned = {}
            camera_delta = {}
            for topic, samples in messages.items():
                mode = policies[topic][0]
                times = stamps[topic]
                if mode == "imu_interval":
                    selected = samples[bisect_right(times, lower_ns):bisect_right(times, timestamp)]
                elif mode == "scan_overlap":
                    start = bisect_right(scan_ends[topic], lower_ns)
                    stop = bisect_right(times, timestamp)
                    selected = [sample for sample in samples[start:stop] if sample.scan_end_ns > lower_ns]
                else:
                    selected = nearest_messages(samples, times, timestamp, n, before, after)
                    if mode == "camera_nearest":
                        selected = [sample for sample in selected if abs(sample.timestamp_ns - timestamp) <= timing.camera_max_delta_ns]
                        camera_delta[topic] = [sample.timestamp_ns - timestamp for sample in selected]
                aligned[topic] = selected
            row = {
                "frame_index": int(timeline.frame_indices[raw_row]),
                "sweep_index": sweep,
                "timestamp_ns": timestamp,
                "interval_start_ns": lower_ns,
                "adc_start_ns": int(timeline.starts[raw_row]),
                "adc_end_ns": int(timeline.ends[raw_row]),
                "motor_angle_adc_mid_deg": motor_angle,
                "byte_offset": index * timeline.frame_bytes,
                "source_byte_offset": raw_row * timeline.frame_bytes,
                "topics": aligned,
                "camera_delta_ns": camera_delta,
            }
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            lower_ns, previous_sweep = timestamp, sweep
