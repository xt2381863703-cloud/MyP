import csv
from pathlib import Path

import numpy as np

from ..io.output import new_output
from ..io.rf import read_rf_sweep


UNKNOWN = "unknown"


def load_observations(path, min_span, min_confidence, sweep):
    source = read_rf_sweep(path, sweep)
    amplitude = source["scattering_relative_amplitude"]
    spread = source["scattering_angular_spread_rad"]
    span = source["scattering_view_span_rad"]
    confidence = source["scattering_confidence"]
    world = source["scattering_xyz_world_m"]
    profile = str(source["scattering_profile"])
    valid = (
        np.isfinite(amplitude) & np.isfinite(spread) & np.isfinite(span) & np.isfinite(confidence)
        & (amplitude > 0) & (spread >= 0) & (span >= min_span) & (confidence >= min_confidence)
    )
    features = np.column_stack((np.log1p(1000 * np.maximum(amplitude, 0)), spread))
    return features, valid, world, profile


def labels(path, count):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["point_index", "material"]:
            raise ValueError(f"{path} 需要 point_index,material 表头")
        indices, classes = [], []
        for row in reader:
            index, name = int(row["point_index"]), row["material"].strip()
            if not 0 <= index < count or not name or name.casefold() == UNKNOWN:
                raise ValueError(f"{path} 第 {reader.line_num} 行的观测编号或材质名无效")
            indices.append(index)
            classes.append(name)
    if not indices or len(set(indices)) != len(indices):
        raise ValueError(f"{path} 需要非空且不重复的观测编号")
    return np.asarray(indices), np.asarray(classes)


def squared_distances(points, bank):
    return np.maximum((points**2).sum(axis=1)[:, None] + (bank**2).sum(axis=1) - 2 * points @ bank.T, 0)


def train_material(samples, output, min_span, min_confidence):
    features, names = [], []
    dropped = 0
    profile = None
    seen = set()
    for rf_path, annotation, sweep in samples:
        rf_file = Path(rf_path).resolve()
        signature, valid, _, found = load_observations(rf_file, min_span, min_confidence, sweep)
        profile = found if profile is None else profile
        if profile != found:
            raise ValueError("材质训练样本须使用同一雷达与散射成像配置")
        indices, classes = labels(Path(annotation), len(valid))
        keys = {(rf_file, sweep, int(index)) for index in indices}
        if seen.intersection(keys):
            raise ValueError(f"{rf_file} 的材质标注在多个样本中重复")
        seen.update(keys)
        selected = valid[indices]
        dropped += np.count_nonzero(~selected)
        features.append(signature[indices[selected]])
        names.append(classes[selected])
    bank = np.concatenate(features).astype(np.float64)
    names = np.concatenate(names)
    classes, codes, counts = np.unique(names, return_inverse=True, return_counts=True)
    if len(classes) < 2 or np.any(counts < 2):
        raise ValueError(f"当前有 {len(bank)} 条有效标注，过滤 {dropped} 条低覆盖或低可信观测。需要至少两种材质，每种至少两条有效标注")
    centre = np.median(bank, axis=0)
    scale = np.maximum(bank.std(axis=0), np.array([0.05, 0.005]))
    bank = (bank - centre) / scale
    gates = []
    for code in range(len(classes)):
        group = bank[codes == code]
        nearest = []
        for start in range(0, len(group), 256):
            rows = group[start:start + 256]
            distance = squared_distances(rows, group)
            distance[np.arange(len(rows)), start + np.arange(len(rows))] = np.inf
            nearest.extend(distance.min(axis=1))
        gates.append(max(float(np.quantile(nearest, 0.95)), 0.01))
    with new_output(output) as stream:
        np.savez(
            stream, format=1, profile=profile, centering=centre, scales=scale, samples=bank, codes=codes,
            classes=classes, distance_gates=gates, min_span=min_span, min_confidence=min_confidence,
        )
    print(f"已保存 {len(classes)} 种材质的 {len(bank)} 条参考观测，过滤 {dropped} 条低覆盖或低可信观测")


def classify_material(path, model, output, sweep):
    with np.load(model, allow_pickle=False) as trained:
        if trained["format"].item() != 1:
            raise ValueError("不支持此材质模型版本")
        features, valid, world, profile = load_observations(
            path, trained["min_span"].item(), trained["min_confidence"].item(), sweep,
        )
        if trained["profile"].item() != profile:
            raise ValueError("材质模型与 RF 文件的雷达或散射成像配置不一致")
        bank, codes, classes = trained["samples"], trained["codes"], trained["classes"]
        gates = trained["distance_gates"]
        scaled = (features[valid] - trained["centering"]) / trained["scales"]
    indices = np.flatnonzero(valid)
    assigned = np.full(len(features), UNKNOWN, dtype=f"<U{max(len(UNKNOWN), max(map(len, classes)))}")
    vote_fraction = np.zeros(len(features), dtype=np.float32)
    count = min(5, len(bank))
    for start in range(0, len(indices), 256):
        rows = indices[start:start + 256]
        measured = scaled[start:start + 256]
        distances = squared_distances(measured, bank)
        nearest = np.argpartition(distances, count - 1, axis=1)[:, :count]
        distance = np.take_along_axis(distances, nearest, axis=1)
        neighbor = codes[nearest]
        weight = 1 / np.maximum(np.sqrt(distance), 0.01)
        votes = (weight[..., None] * (neighbor[..., None] == np.arange(len(classes)))).sum(axis=1)
        winner = votes.argmax(axis=1)
        fraction = votes.max(axis=1) / votes.sum(axis=1)
        winner_distance = np.min(np.where(neighbor == winner[:, None], distance, np.inf), axis=1)
        confident = (fraction >= 0.65) & (winner_distance <= gates[winner])
        vote_fraction[rows] = fraction
        assigned[rows[confident]] = classes[winner[confident]]
    with new_output(output) as stream:
        np.savez(stream, point_index=np.arange(len(world)), xyz_world_m=world, material=assigned, vote_fraction=vote_fraction)
    print(f"已分类 {np.count_nonzero(assigned != UNKNOWN)} / {len(assigned)} 条散射观测")
