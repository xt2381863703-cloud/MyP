在仓库根目录使用 PyTorch 环境运行。先运行 [data_init](../data_init/README.md)。

## 位姿估计与查看可用圈号

位姿估计固定采用平面平移，同时保留 IMU 估计的三维姿态。程序按 [data_init/config.yaml](../data_init/config.yaml) 的 `input_dir` 和 `output_dir` 找到已提取的采集。[preparation/config.yaml](config.yaml) 中的 `pose_estimation` 对所有采集生效。静止段时间相对于每组 IMU 的第一条采样。

默认读取各提取目录下的 `lidar_imu.npz`，来源标记为 `jt128_lidar_imu`。也可用 `imu_filename` 指定来源标记为 `independent_imu` 的独立 IMU。两种文件均须包含 `timestamp_ns`、`acceleration_body_m_s2`、`angular_velocity_body_rad_s` 和 `imu_origin_body_m`。

```bash
python -m preparation
```

位姿保存在各组的提取目录中，默认路径为 `data_init/poses.csv`。已有位姿文件的采集会跳过，缺少 IMU 的采集会报告路径。

## 训练回波增强网络

用 `sweeps` 查询位姿覆盖的雷达圈号。以下示例从一组采集中选训练圈，使用另一组采集中的圈做增强重建。目录和圈号按实际数据填写。每个训练样本依次提供提取目录、位姿 CSV、LiDAR 监督数据和圈号。

```bash
TRAIN_CAPTURE=/path/to/training_capture/data_init
RF_CAPTURE=/path/to/reconstruction_capture/data_init
CHECKPOINT=outputs/preparation/enhancer.pt

python -m preparation sweeps --capture "$TRAIN_CAPTURE" --poses "$TRAIN_CAPTURE/poses.csv"
python -m preparation sweeps --capture "$RF_CAPTURE" --poses "$RF_CAPTURE/poses.csv"

python -m preparation train \
  --sample "$TRAIN_CAPTURE" "$TRAIN_CAPTURE/poses.csv" "$TRAIN_CAPTURE/lidar.npz" 12 \
  --sample "$TRAIN_CAPTURE" "$TRAIN_CAPTURE/poses.csv" "$TRAIN_CAPTURE/lidar.npz" 30 \
  --motor-angle-correction-deg "${MOTOR_CORRECTION_DEG:-0}" \
  --epochs 3 --steps-per-sweep 5 --output "$CHECKPOINT"
```

`MOTOR_CORRECTION_DEG` 取位姿估计配置中的角度修正，默认为 `0`。训练将该值保存在检查点中，增强重建时自动读取。训练和重建使用兼容的雷达波形与通道配置。检查点和 RF 输出使用新路径。

## 增强重建与出图

增强重建使用雷达 ADC、电机角度、平台位姿和训练好的检查点。JT128 内置 IMU 可用于生成该位姿。LiDAR 点云和相机数据用于训练或输出定稿后的评估。`rf_amplitude` 保存增强后的三维幅度网格，轴顺序为方位、俯仰、距离。`--include-baseline` 同时保存 `baseline_rf_amplitude`，便于比较同一圈的增强前后结果。

```bash
RF_SWEEP=40
RF="outputs/preparation/rf_${RF_SWEEP}.npz"
python -m preparation reconstruct --capture "$RF_CAPTURE" --poses "$RF_CAPTURE/poses.csv" \
  --sweep "$RF_SWEEP" --checkpoint "$CHECKPOINT" --include-baseline --output "$RF"
```

用 Matplotlib 将增强幅度沿俯仰轴取最大值，生成同名的距离–方位 PNG。

```bash
python - "$RF" <<'PY'
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

rf = Path(sys.argv[1])
with np.load(rf, allow_pickle=False) as data:
    azimuth = np.rad2deg(data["azimuth_rad"])
    ranges = data["range_m"]
    amplitude = data["rf_amplitude"].max(axis=1).T

fig, ax = plt.subplots(layout="constrained")
image = ax.pcolormesh(azimuth, ranges, amplitude, shading="auto")
ax.set(xlabel="Azimuth (deg)", ylabel="Range (m)")
fig.colorbar(image, ax=ax, label="RF amplitude")
with rf.with_suffix(".png").open("xb") as output:
    fig.savefig(output, format="png", dpi=150)
PY
```

仅运行基线重建时，可跳过 `train`，并在 `reconstruct` 中省略 `--checkpoint` 和 `--include-baseline`。有电机角度修正时，使用 `--motor-angle-correction-deg` 传入与位姿估计相同的值。

RF 输出写入后，可用 LiDAR 做独立评估。

```bash
python -m preparation evaluate --output-file "$RF" \
  --poses "$RF_CAPTURE/poses.csv" --lidar "$RF_CAPTURE/lidar.npz"
```

## 材质分类

将示例中的路径替换为已标注的 RF 文件和对应的标签 CSV。CSV 表头为 `point_index,material`。

```bash
python -m preparation train-material \
  --sample /path/to/annotated_rf.npz /path/to/material_labels.csv \
  --output outputs/preparation/material_model.npz

python -m preparation classify-material --rf outputs/preparation/rf_40.npz \
  --model outputs/preparation/material_model.npz --output outputs/preparation/material_40.npz
```
