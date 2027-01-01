在仓库根目录使用 PyTorch 环境运行。先运行 [data_init](../data_init/README.md)，再将下面的采集目录、独立 IMU 路径和圈号替换为实际值。输出路径须使用新文件。

## 位姿估计与查看可用圈号

```bash
CAPTURE=/path/to/capture/data_init
INDEPENDENT_IMU=/path/to/independent_imu.npz

python -m preparation estimate-poses --capture "$CAPTURE" --imu "$INDEPENDENT_IMU" \
  --translation planar --motor-angle-correction-deg "${MOTOR_CORRECTION_DEG:-0}" \
  --output outputs/preparation/poses.csv

python -m preparation sweeps --capture "$CAPTURE" --poses outputs/preparation/poses.csv
```

## 训练、重建与评估

```bash
python -m preparation train \
  --sample "$CAPTURE" outputs/preparation/poses.csv "$CAPTURE/lidar.npz" 12 \
  --sample "$CAPTURE" outputs/preparation/poses.csv "$CAPTURE/lidar.npz" 30 \
  --motor-angle-correction-deg "${MOTOR_CORRECTION_DEG:-0}" \
  --epochs 3 --steps-per-sweep 5 --output outputs/preparation/enhancer.pt

python -m preparation reconstruct --capture "$CAPTURE" --poses outputs/preparation/poses.csv \
  --sweep 40 --checkpoint outputs/preparation/enhancer.pt --include-baseline \
  --output outputs/preparation/rf_40.npz --echo-output outputs/preparation/echo_40.npz

python -m preparation evaluate --output-file outputs/preparation/rf_40.npz \
  --poses outputs/preparation/poses.csv --lidar "$CAPTURE/lidar.npz"
```

仅运行基线重建时，可跳过 `train`，并在 `reconstruct` 中省略 `--checkpoint` 和 `--include-baseline`。有电机角度修正时，使用 `--motor-angle-correction-deg` 传入与位姿估计相同的值。

## 材质分类

将示例中的路径替换为已标注的 RF 文件和对应的标签 CSV。CSV 表头为 `point_index,material`。

```bash
python -m preparation train-material \
  --sample /path/to/annotated_rf.npz /path/to/material_labels.csv \
  --output outputs/preparation/material_model.npz

python -m preparation classify-material --rf outputs/preparation/rf_40.npz \
  --model outputs/preparation/material_model.npz --output outputs/preparation/material_40.npz
```
