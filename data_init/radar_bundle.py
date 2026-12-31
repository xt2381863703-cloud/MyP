import csv
import json
import shutil

import numpy as np
import yaml

from .radar import RADAR_NAME


RADAR_FILES = (
    RADAR_NAME, "radar_frames.csv", "motor_angles.csv", "motor_time.csv", "esp_gpio_events.csv",
    "adc_data.json", "radar_config.yaml", "rotation_clock_report.json",
)


def write_adc(path, timeline, rows):
    frame_bytes = timeline.frame_bytes
    runs = np.split(rows, np.flatnonzero(np.diff(rows) != 1) + 1)
    with timeline.binary.open("rb") as source, path.open("xb") as output:
        for run in runs:
            source.seek(int(run[0]) * frame_bytes)
            remaining = len(run) * frame_bytes
            while remaining:
                block = source.read(min(remaining, 1024 * 1024))
                if not block:
                    raise ValueError(f"{timeline.binary} 在提取所选 ADC 帧时提前结束")
                output.write(block)
                remaining -= len(block)


def bracket_indices(times, ranges):
    selected = np.zeros(len(times), dtype=bool)
    for lower, upper in ranges:
        begin = max(0, np.searchsorted(times, lower, side="left") - 1)
        end = np.searchsorted(times, upper, side="right") + 1
        selected[begin:end] = True
    return np.flatnonzero(selected)


def write_radar_bundle(capture, output, timeline, rows, ranges):
    write_adc(output / RADAR_NAME, timeline, rows)
    with (capture / "radar_frames.csv").open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source)
        with (output / "radar_frames.csv").open("x", encoding="utf-8", newline="") as destination:
            writer = csv.writer(destination)
            writer.writerow(next(reader))
            keep = set(rows.tolist())
            writer.writerows(row for index, row in enumerate(reader) if index in keep)

    motor = timeline.motor
    motor_ranges = [(start + motor.offset_ns, end + motor.offset_ns) for start, end in ranges]
    indices = bracket_indices(motor.times, motor_ranges)
    with (output / "motor_angles.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("timestamp_ns", "angle_home_deg", "clock_segment"))
        writer.writerows(zip(
            motor.times[indices].tolist(), motor.angles[indices].tolist(), motor.segments[indices].tolist(),
        ))

    for name, key in (("motor_time.csv", "timestamp_ns"), ("esp_gpio_events.csv", "edge_realtime_ns")):
        with (capture / name).open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            records = list(reader)
        selected = set()
        groups = ("I", "D") if name == "esp_gpio_events.csv" else (None,)
        for kind in groups:
            group = [
                (int(row[key]), index) for index, row in enumerate(records)
                if row[key] and (kind is None or row["kind"] == kind)
            ]
            group.sort()
            times = np.asarray([item[0] for item in group], dtype=np.int64)
            selected.update(group[index][1] for index in bracket_indices(times, motor_ranges))
        if name == "esp_gpio_events.csv":
            selected.update(index for index, row in enumerate(records) if row["kind"] == "RADAR_STOP")
        with (output / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records[index] for index in sorted(selected))

    metadata = {
        "radar_bin": RADAR_NAME,
        "frame_bytes": timeline.frame_bytes,
        "frames_written": len(rows),
        "data_bytes": len(rows) * timeline.frame_bytes,
        "first_hardware_frame_index": int(timeline.frame_indices[rows[0]]),
        "last_hardware_frame_index": int(timeline.frame_indices[rows[-1]]),
        "sweep_intervals_ns": timeline.intervals.tolist(),
        "motor_time_offset_ns": motor.offset_ns,
        "max_motor_gap_ns": motor.max_gap_ns,
    }
    source_metadata = timeline.metadata
    metadata["motor_steps_per_rev"] = source_metadata["motor_steps_per_rev"]
    metadata["hardware_trigger"] = {
        key: source_metadata["hardware_trigger"][key] for key in ("start", "motor_start", "stop")
    }
    (output / "adc_data.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (output / "radar_config.yaml").write_text(yaml.safe_dump({"radar": timeline.waveform}), encoding="utf-8")
    shutil.copyfile(capture / "rotation_clock_report.json", output / "rotation_clock_report.json")
