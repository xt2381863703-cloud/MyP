在仓库根目录使用 PyTorch 环境运行。先用 [data_init](../data_init/README.md) 提取数据并生成 `poses.csv`。

## RF 成像

在 [config.yaml](config.yaml) 中将 `task` 设为 `reconstruct`，并设置 `rf.capture_dir`。可填写原始采集目录或提取目录。两种模式使用同一条命令。

```bash
python -m preparation
```

成像按每个 chirp 的平台位姿和电机角度确定 Tx/Rx 位置。对每个方位和俯仰方向，按波长补偿各观测的相位，在旋转孔径内相干合成回波，再做距离 FFT，生成三维 RF 幅度。原始回波和网络增强后的回波使用同一成像流程。

- `rf.visualize_sweeps` 填要出图的圈号，例如 `[28, 29]`。关闭网络时，只处理列表中的圈，每圈生成一张 `rf_baseline_<圈号>_panorama.png`。
- 启用网络时，从所选采集的提取目录读取 `pre_output/enhancer.pt`，将所有有连续位姿覆盖的完整圈写入 `pre_output/rf.npz`。列表中的圈另存为 `rf_<圈号>_panorama.png`。列表填 `[]` 可关闭 PNG。
- PNG 写入仓库的 `outputs/preparation/<采集名称>/`。每圈输出一张 360° 全景距离图，横轴为方位，纵轴为俯仰。每个像素取该方向上最强 RF 回波对应的距离，近处亮、远处暗，无有效回波的位置为黑色。最强回波可能来自杂波或多径。
- `rf.npz` 中的 `sweep_ids` 记录圈号，`sweeps/<圈号>/rf_amplitude` 保存单圈的完整三维幅度，轴顺序为方位、俯仰、距离。`rf.include_baseline` 可同时保存各圈的 `baseline_rf_amplitude`。`rf.save_echo` 可额外生成 `pre_output/echo.npz`，按同样的圈号分组保存增强回波。

将 `task` 设为 `sweeps` 后运行同一命令，可查看所选采集中雷达、电机和位姿共同覆盖的完整圈号。从零开始编号，按采集时间排列。

## 训练回波增强网络

在 [net/config.yaml](net/config.yaml) 的 `samples` 中填写训练采集和圈号。位姿和默认的 LiDAR 训练数据来自该采集的提取目录。训练使用 [config.yaml](config.yaml) 的成像网格和散射参数。

```bash
python -m preparation.net
```

检查点保存到 `output_capture_dir` 对应提取目录的 `pre_output/enhancer.pt`。该项为 `null` 时使用首个训练样本的采集目录。网络成像从检查点读取训练时使用的电机角度修正。训练和成像须使用兼容的雷达波形与通道配置。

## 评估与材质分类

RF 成像读取雷达回波、电机角度和平台位姿。JT128 内置 IMU 可用于生成位姿。LiDAR 点云用于训练和 RF 输出定稿后的独立评估。

在 [config.yaml](config.yaml) 中设置 `task` 和对应配置段，然后运行 `python -m preparation`。

- `evaluate` 使用 `evaluation`，填写采集目录和已保存的 RF NPZ，评估指标输出到终端。
- `train_material` 使用 `material_training`，填写 RF NPZ 和标签 CSV。CSV 表头为 `point_index,material`。
- `classify_material` 使用 `material_classification`，读取已保存的 RF NPZ 和材质模型。材质模型和分类结果写入各任务所选采集提取目录的 `pre_output/`。

评估、材质训练和分类统一使用当前成像生成的多圈 `rf.npz`，并在 `sweep` 中填写文件里的圈号。
