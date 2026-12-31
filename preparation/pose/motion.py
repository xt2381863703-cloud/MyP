import csv
from dataclasses import dataclass
from io import TextIOWrapper

import numpy as np

from ..radar.capture import C, RadarRecording
from .geometry import POSE_COLUMNS, PoseTrack, multiply_quaternions, quaternion_matrix
from ..io.output import new_output


def cumulative_integral(values, timestamps_s):
    increments = 0.5 * (values[1:] + values[:-1]) * np.diff(timestamps_s)[:, None]
    return np.vstack((np.zeros(values.shape[1]), np.cumsum(increments, axis=0)))


def interpolate(times, support_times, values):
    return np.stack([np.interp(times, support_times, axis) for axis in values.T], axis=-1)


@dataclass
class InertialTrack:
    attitude: PoseTrack
    inertial_velocity: np.ndarray
    time_origin_ns: int

    @classmethod
    def read(cls, args):
        with np.load(args.imu, allow_pickle=False) as source:
            if "sensor_source" not in source or source["sensor_source"].item() != "independent_imu":
                raise ValueError("位姿估计需要标明 sensor_source=independent_imu 的独立 IMU；JT128 IMU 用于离线对齐")
            stamps = source["timestamp_ns"] - round(args.imu_time_offset_s * 1e9)
            acceleration = source["acceleration_body_m_s2"]
            gyro = source["angular_velocity_body_rad_s"]
            lever = source["imu_origin_body_m"]
        if (
            stamps.ndim != 1 or not np.issubdtype(stamps.dtype, np.integer) or len(stamps) < 2
            or acceleration.shape != (len(stamps), 3) or gyro.shape != acceleration.shape or lever.shape != (3,)
            or not all(np.isfinite(value).all() for value in (acceleration, gyro, lever))
        ):
            raise ValueError("原始 IMU 文件的时间、加速度、角速度或外参格式无效")
        seconds = (stamps - stamps[0]) * 1e-9
        dt = np.diff(seconds)
        if np.any(dt <= 0) or dt.max() > 0.06:
            raise ValueError("IMU 时间须严格递增，前后采样间隙须在 60 ms 以内")
        stationary = (seconds >= args.stationary_start_s) & (seconds <= args.stationary_start_s + args.stationary_duration_s)
        if np.count_nonzero(stationary) < 20 or np.ptp(seconds[stationary]) < 0.9 * args.stationary_duration_s:
            raise ValueError("指定的静止初始化区间没有足够的 IMU 覆盖")
        gravity = np.median(acceleration[stationary], axis=0)
        gyro_bias = np.median(gyro[stationary], axis=0)
        gravity_norm = np.linalg.norm(gravity)
        if (
            not 8.8 <= gravity_norm <= 10.8 or np.linalg.norm(gyro_bias) > 0.1
            or np.linalg.norm(gyro[stationary].std(axis=0)) > 0.06
            or np.linalg.norm(acceleration[stationary].std(axis=0)) > 0.55
        ):
            raise ValueError("指定静止段的惯性读数波动过大，或 IMU 单位和量程不符")
        gyro = gyro - gyro_bias
        up = gravity / gravity_norm
        if up[2] < -0.95:
            raise ValueError("车体 Z 轴与静止 IMU 重力方向不一致，请检查 IMU 外参")
        initial = np.r_[up[1], -up[0], 0.0, 1 + up[2]]
        initial /= np.linalg.norm(initial)
        anchor = np.flatnonzero(stationary)[0]
        stamps, acceleration, gyro = stamps[anchor:], acceleration[anchor:], gyro[anchor:]
        seconds = (stamps - stamps[0]) * 1e-9
        increments = 0.5 * (gyro[:-1] + gyro[1:]) * np.diff(seconds)[:, None]
        angle = np.linalg.norm(increments, axis=1)
        delta = np.column_stack((0.5 * increments * np.sinc(angle[:, None] / (2 * np.pi)), np.cos(angle / 2)))
        quaternions = np.empty((len(stamps), 4))
        quaternions[0] = initial
        for row, change in enumerate(delta, 1):
            attitude = multiply_quaternions(quaternions[row - 1], change)
            quaternions[row] = attitude / np.linalg.norm(attitude)
        orientation = quaternion_matrix(quaternions)
        acceleration_world = (orientation @ acceleration[..., None])[..., 0] - [0, 0, gravity_norm]
        gyro_world = (orientation @ gyro[..., None])[..., 0]
        lever_world = orientation @ lever
        velocity = cumulative_integral(acceleration_world, seconds) - np.cross(gyro_world, lever_world)
        track = PoseTrack(stamps, np.zeros_like(velocity), quaternions, 60_000_000)
        return cls(track, velocity, int(stamps[0]))

    def seconds(self, stamps):
        return (stamps - self.time_origin_ns) * 1e-9


def range_peaks(spectrum, positive_bins, separation):
    power = (np.abs(spectrum[:, :, positive_bins]) ** 2).mean(axis=1)
    radius = max(1, separation // 2)
    window = 2 * radius + 1
    pad = np.pad(power, ((radius, radius), (0, 0)), mode="edge")
    total = np.vstack((np.zeros(power.shape[1]), np.cumsum(pad, axis=0)))
    smooth = (total[window:] - total[:-window]) / window
    background = np.median(smooth, axis=1, keepdims=True).clip(min=1e-12)
    snr = smooth / background
    middle = smooth[1:-1, 1:-1]
    peak = (
        (middle > smooth[:-2, 1:-1]) & (middle >= smooth[2:, 1:-1])
        & (middle > smooth[1:-1, :-2]) & (middle >= smooth[1:-1, 2:])
        & (snr[1:-1, 1:-1] >= 8)
    )
    times, bins = np.nonzero(peak)
    times, bins = times + 1, bins + 1
    rank = np.argsort(-smooth[times, bins], kind="stable")
    suppressed = np.zeros_like(smooth, dtype=bool)
    selected = []
    for row in rank:
        time, distance = times[row], bins[row]
        if not suppressed[time, distance]:
            selected.append((time, positive_bins[distance], snr[time, distance]))
            suppressed[max(0, time - separation):time + separation + 1, max(0, distance - 2):distance + 3] = True
    return selected


def doppler_ridge(windows, taper, valid, fft_size, dt, wavelength):
    """Vote for a frequency supported by adjoining, geometrically aligned spectra."""
    windowed = windows * taper[None, None, :, None]
    spectrum = np.fft.fft(windowed, n=fft_size, axis=2)
    power = (np.abs(spectrum) ** 2).sum(axis=-1)
    envelope = np.linalg.norm(windowed, axis=-1).sum(axis=-1)
    coherence = np.sqrt(power) / envelope[..., None].clip(min=1e-12)
    left, right = np.roll(power, 1, axis=-1), np.roll(power, -1, axis=-1)
    local_max = (power > left) & (power >= right)
    strong = (coherence >= 0.60) & (coherence >= 0.75 * coherence.max(axis=-1, keepdims=True))
    peaks = np.where(local_max & strong & valid[..., None], coherence, 0)

    # Allow small frequency changes after rotation compensation. The limit is
    # expressed in radial m/s, independently of slow-time zero padding.
    tolerance = max(1, round(0.07 * 2 * fft_size * dt / wavelength))
    nearby = peaks.copy()
    for offset in range(1, tolerance + 1):
        nearby = np.maximum(nearby, np.roll(peaks, offset, axis=-1))
        nearby = np.maximum(nearby, np.roll(peaks, -offset, axis=-1))
    middle = windows.shape[1] // 2
    support = nearby > 0
    # A dropout ends the visible interval in that direction, even where a
    # similar return reappears later in the same range bin.
    support[:, :middle + 1] = np.logical_and.accumulate(support[:, :middle + 1][:, ::-1], axis=1)[:, ::-1]
    support[:, middle:] = np.logical_and.accumulate(support[:, middle:], axis=1)
    enough = (support.sum(axis=1) >= 4) & support[:, middle - 1] & support[:, middle + 1]
    weights = np.minimum(envelope / envelope[:, middle, None].clip(min=1e-12), 1)
    votes = np.where(enough, (nearby * support * weights[..., None]).sum(axis=1), 0)
    seed = votes.argmax(axis=-1)
    row = np.arange(len(seed))
    found = votes[row, seed] > 0

    offsets = np.arange(-tolerance, tolerance + 1)
    options = (seed[:, None] + offsets) % fft_size
    columns = np.arange(windows.shape[1])
    local = peaks[row[:, None, None], columns[None, :, None], options[:, None, :]]
    pick = local.argmax(axis=-1)
    frequency_offset = offsets[pick]
    peak = (seed[:, None] + frequency_offset) % fft_size
    power_index = (row[:, None], columns[None], peak)
    peak_power = power[power_index]
    before, after = left[power_index], right[power_index]
    fractional = (0.5 * (after - before) / (2 * peak_power - before - after).clip(min=1e-18)).clip(-0.5, 0.5)
    on_ridge = support[row[:, None], columns[None], seed[:, None]]
    importance = peaks[power_index] * weights * on_ridge
    mean_offset = ((frequency_offset + fractional) * importance).sum(axis=1) / importance.sum(axis=1).clip(min=1e-12)
    frequency_bin = (seed + mean_offset + fft_size / 2) % fft_size - fft_size / 2
    radial_speed = -frequency_bin * wavelength / (2 * fft_size * dt)
    ridge_quality = (peaks[power_index] * on_ridge).sum(axis=1) / windows.shape[1]
    return radial_speed, ridge_quality, found


def doppler_observations(recording, imu, intervals, correction):
    radar = recording.radar
    samples = radar["adc_samples"]
    slope, sample_rate = radar["slope_hz_s"], radar["sample_rate_hz"]
    frequency = radar["start_hz"] + slope * (radar["adc_start_s"] + (samples - 1) / (2 * sample_rate))
    wavelength = C / frequency
    range_step = C * sample_rate / (2 * slope * samples)
    ranges = np.arange(samples // 2) * range_step
    bins = np.flatnonzero((ranges >= recording.grid["range_min_m"]) & (ranges <= recording.grid["range_max_m"]))
    if len(bins) < 3:
        raise ValueError("多普勒估计至少需要三个有效距离 bin")
    spacing = np.diff(radar["rx_z_m"])
    if not len(spacing) or np.any(spacing <= 0) or not np.allclose(spacing, spacing[0], atol=1e-5):
        raise ValueError("多普勒估计需要等间距的垂直 RX 阵列")
    window = np.hanning(samples)
    channel = np.exp(-1j * np.deg2rad(radar["channel_phase_deg"][:recording.nrx]))
    nominal_dt = np.median(np.diff(recording.times)) * 1e-9
    half_window = max(5, round(0.009 / nominal_dt))
    window_step = max(1, round(0.004 / nominal_dt))
    window_centres = np.arange(-3, 4) * window_step
    pair_padding = half_window + int(window_centres[-1])
    slow_window = np.hanning(2 * half_window + 1)
    slow_size = 1 << (8 * len(slow_window) - 1).bit_length()
    window_indices = pair_padding + window_centres[:, None] + np.arange(-half_window, half_window + 1)
    observations = []
    for begin, end in intervals:
        padding_ns = round(pair_padding * nominal_dt * 1e9)
        rows = recording.timeline.rows_between(begin - padding_ns, end + padding_ns)
        time = recording.timeline.chirp_times[rows, 0, 0]
        valid = (time >= imu.attitude.times[0]) & (time <= imu.attitude.times[-1])
        rows, time = rows[valid], time[valid]
        if len(rows) <= 2 * pair_padding + 1:
            continue
        median_dt = np.median(np.diff(time))
        echo = recording.decode(rows)[:, 0, 0]
        spectrum = np.fft.fft((echo - echo.mean(axis=-1, keepdims=True)) * window, axis=-1)[:, :, :samples // 2]
        spectrum *= channel[None, :, None]
        peaks = range_peaks(spectrum, bins, max(1, int(0.012e9 / median_dt)))
        peaks = [(index, distance, power) for index, distance, power in peaks if (
            pair_padding <= index < len(rows) - pair_padding and begin <= recording.times[rows[index]] < end
        )]
        if not peaks:
            continue
        index = np.array([peak[0] for peak in peaks])
        distance = np.array([peak[1] for peak in peaks])
        quality = np.array([peak[2] for peak in peaks])
        ix = index[:, None] + np.arange(-pair_padding, pair_padding + 1)
        selected = spectrum[ix, :, distance[:, None]]
        rx_center = selected[:, window_indices[len(window_centres) // 2]]
        received = rx_center[:, :, 1:] * rx_center[:, :, :-1].conj()
        coherent = received.sum(axis=(1, 2))
        elevation_score = np.abs(coherent) / np.abs(received).sum(axis=(1, 2)).clip(min=1e-12)
        pitch = np.arcsin((-np.angle(coherent) * wavelength / (2 * np.pi * spacing.mean())).clip(-1, 1))
        _, body = imu.attitude.at(time)
        centre, mount = recording.antenna_body(time, correction)
        # At Tx0 the path midpoint has the TX0/RX mean height.
        centre += mount[..., :, 2] * ((radar["tx_z_m"][0] + np.mean(radar["rx_z_m"])) / 2)
        antenna_world = (body @ centre[..., None])[..., 0]
        local_ray = np.column_stack((np.zeros(len(index)), np.cos(pitch), np.sin(pitch)))
        direction = (body[index] @ mount[index] @ local_ray[..., None])[..., 0]
        target = antenna_world[index] + ranges[distance, None] * direction
        path = np.linalg.norm(target[:, None] - antenna_world[ix], axis=-1)
        phase = np.exp(-4j * np.pi * (path - path[:, pair_padding, None]) / wavelength)
        derotated = selected * phase[..., None]
        lag = np.diff(time[ix], axis=1) * 1e-9
        adjacent = (np.diff(recording.frame_indices[rows[ix]], axis=1) == 1) & (
            (lag > 0) & (lag < 1.6 * median_dt * 1e-9)
        )
        valid_windows = adjacent[:, window_indices[:, :-1]].all(axis=-1)
        radial, ridge_quality, found = doppler_ridge(
            derotated[:, window_indices], slow_window, valid_windows, slow_size, median_dt * 1e-9, wavelength,
        )
        good = found & (elevation_score > 0.65) & (np.abs(pitch) < np.deg2rad(40))
        if not np.any(good):
            continue
        observations.append(np.column_stack((
            imu.seconds(time[index[good]]), direction[good], radial[good],
            (np.minimum(quality[good], 30) / 30) * elevation_score[good] * ridge_quality[good],
        )))
    if not observations or not any(len(chunk) for chunk in observations):
        raise ValueError("雷达没有足够稳定的固定反射体多普勒观测")
    measurements = np.concatenate(observations)
    return measurements[np.argsort(measurements[:, 0])]


def robust_velocity(direction, radial, quality, dimensions):
    if len(radial) < 5 * dimensions:
        return None
    rng = np.random.default_rng(0)
    indices = rng.choice(len(radial), (128, dimensions), p=quality / quality.sum())
    basis = direction[indices]
    valid = np.abs(np.linalg.det(basis)) > 0.12
    if not np.any(valid):
        return None
    candidates = np.linalg.solve(basis[valid], radial[indices[valid], None])[..., 0]
    residuals = np.abs(candidates @ direction.T - radial)
    score = np.maximum(0, 1 - (residuals / 0.20) ** 2) @ quality
    residual = residuals[score.argmax()]
    inliers = residual <= 0.22
    for _ in range(3):
        if np.count_nonzero(inliers) < 5 * dimensions or quality[inliers].sum() < 0.35 * quality.sum():
            return None
        weights = quality * inliers * np.minimum(1.0, 0.12 / residual.clip(min=1e-6))
        weighted = direction * np.sqrt(weights[:, None])
        velocity, _, rank, singular = np.linalg.lstsq(weighted, radial * np.sqrt(weights), rcond=None)
        if rank != dimensions or singular[-1] / singular[0] < 0.12:
            return None
        residual = np.abs(direction @ velocity - radial)
        inliers = residual <= 0.22
    if np.count_nonzero(inliers) < 5 * dimensions or quality[inliers].sum() < 0.35 * quality.sum():
        return None
    return velocity, float(np.sqrt(np.mean(residual[inliers] ** 2)))


def fused_positions(imu, observations, period, dimensions):
    sample_times = imu.seconds(imu.attitude.times)
    centre_times = np.arange(observations[0, 0], observations[-1, 0] + 1e-9, period / 4)
    inertial = imu.inertial_velocity[:, :dimensions]
    motion_at_observations = interpolate(observations[:, 0], sample_times, inertial)
    direction = observations[:, 1:1 + dimensions]
    velocity_adjustment = observations[:, 4] - (direction * motion_at_observations).sum(axis=1)
    corrections, knot_times, residuals = [], [], []
    for time in centre_times:
        for half_window in (0.55, 0.8, 1.1):
            first, last = np.searchsorted(observations[:, 0], [time - period * half_window, time + period * half_window])
            if first == last or observations[last - 1, 0] - observations[first, 0] < period * 0.40:
                continue
            nearby = slice(first, last)
            temporal = np.abs(observations[nearby, 0] - time) / (period * half_window)
            weights = observations[nearby, 5] * (1 - 0.5 * temporal)
            fit = robust_velocity(direction[nearby], velocity_adjustment[nearby], weights, dimensions)
            if fit is not None:
                correction, rms = fit
                corrections.append(correction)
                knot_times.append(time)
                residuals.append(rms)
                break
    if len(knot_times) < 2:
        raise ValueError("固定反射体的方向覆盖不足，无法约束平台平移")
    gaps = np.diff(knot_times)
    boundaries = np.r_[0, np.flatnonzero(gaps > period * 1.01) + 1, len(knot_times)]
    if len(boundaries) > 2:
        spans = np.asarray(knot_times)[boundaries[1:] - 1] - np.asarray(knot_times)[boundaries[:-1]]
        best = spans.argmax()
        first, last = boundaries[best:best + 2]
        print(
            f"雷达速度约束有 {len(boundaries) - 2} 处中断，最长 {gaps.max():.2f} s。"
            f"输出最长连续时间段 {knot_times[first]:.2f}–{knot_times[last - 1]:.2f} s（相对 IMU 起点）。",
            flush=True,
        )
        corrections, knot_times, residuals = corrections[first:last], knot_times[first:last], residuals[first:last]
        if len(knot_times) < 2 or knot_times[-1] - knot_times[0] < period:
            raise ValueError("最长连续速度约束不足一整圈，无法用于 RF 成像")
    covered = (sample_times >= knot_times[0]) & (sample_times <= knot_times[-1])
    velocity = inertial[covered] + interpolate(sample_times[covered], np.asarray(knot_times), np.asarray(corrections))
    position = cumulative_integral(velocity, sample_times[covered])
    if dimensions == 2:
        position = np.column_stack((position, np.zeros(len(position))))
    return covered, position, velocity, residuals


def estimate_poses(args, config):
    imu = InertialTrack.read(args)
    recording = RadarRecording(args.capture, config)
    sweep_ids = recording.covered_sweeps(imu.attitude.times[0], imu.attitude.times[-1])
    intervals = recording.timeline.intervals[sweep_ids]
    period = float(np.median(intervals[:, 1] - intervals[:, 0]) * 1e-9)
    observations = doppler_observations(recording, imu, intervals, args.motor_angle_correction_deg)
    dimensions = 2 if args.translation == "planar" else 3
    covered, positions, velocity, residuals = fused_positions(imu, observations, period, dimensions)
    stamps = imu.attitude.times[covered] + round(recording.radar["pose_time_offset_s"] * 1e9)
    with new_output(args.output) as stream:
        text = TextIOWrapper(stream, encoding="utf-8", newline="")
        writer = csv.writer(text, lineterminator="\n")
        writer.writerow(POSE_COLUMNS)
        writer.writerows((stamp, *p, *q) for stamp, p, q in zip(stamps, positions, imu.attitude.quaternions[covered]))
        text.flush()
        text.detach()
    duration = (stamps[-1] - stamps[0]) * 1e-9
    print(
        f"已输出 {len(stamps)} 条位姿，覆盖 {duration:.2f} s。"
        f"使用 {len(observations)} 条多普勒观测、{len(residuals)} 个速度更新。"
        f"速度峰值 {np.linalg.norm(velocity, axis=1).max():.3f} m/s，径向拟合 RMS 中位数 {np.median(residuals):.3f} m/s。"
    )
