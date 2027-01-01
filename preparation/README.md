# 回波增强与 RF 反射体成像

`preparation` 从 IWR1843/DCA1000 的复数 ADC、连续电机角度和平台位姿生成三维 RF 幅值体。每个 Tx 使用自己的采样时间和 Tx/Rx 路径长度做相位补偿，成像网格固定在转圈中点的世界位姿。同一静止位置在不同时间的遮挡和天线视场由各次观测处理。

参考 PanoRadar，在整段离线雷达采集的完整转圈内按 Tx、Rx 和 ADC 采样点估计复数均值，扣除相对雷达固定的回波与前端杂波。测速、回波增强和 RF 成像共用这一步。成像以实测天线位置计算逐 Tx/Rx 路径长度，并使用距离窗和方位孔径窗做相干合成。

训练以去运动畸变后的激光点云监督可见表面距离，在原始雷达具有回波证据的射线上约束轮廓和表面峰值，同时约束前表面之后已经测到的反射。网络用有界的实数增益增强复数距离谱，在同一雷达帧和距离 bin 上保留各通道相对相位。逆 FFT 得到增强 ADC 后，再使用同一相干成像算子生成 RF 幅值体。

## 代码目录

- `__main__.py` 解析命令行参数并分发命令。
- `radar/` 负责读取预处理回波、解码 ADC 和 RF 成像，重建流程在 `radar/reconstruction.py`。
- `pose/` 负责平台运动估计、位姿插值和坐标变换。
- `learning/` 负责回波增强、几何监督、训练、离线评估和材质分类。训练与评估入口分别调用 `learning/training.py` 和 `learning/evaluation.py`。
- `io/` 负责输出文件写入。

## 采集与输入

- 先运行 [data_init](../data_init/README.md) 生成采集目录下的 `data_init/`。成像读取裁剪后的 `preparation_data.bin`、逐帧时间、波形、电机角度轨迹和 `adc_data.json` 中的圈界。圈号沿用预处理结果，每个 chirp 的采样中点由已导出的帧 ADC 时间窗和波形计算。
- 位姿由 `estimate-poses` 根据雷达原始回波、电机角度和原始 IMU 计算，输出 `timestamp_ns,x,y,z,qx,qy,qz,qw` 格式的 CSV。时间为 UNIX 纳秒，位姿表示项目 `base_coordinate` 到同一局部世界坐标系的刚体变换。位置单位为米，四元数顺序为 `xyzw`。
- `estimate-poses` 接收独立惯性传感器的 NPZ，字段为 `timestamp_ns`、`acceleration_body_m_s2`、`angular_velocity_body_rad_s`、`imu_origin_body_m` 和 `sensor_source=independent_imu`。静止段默认使用 IMU 记录开始后的 2 秒，也可用 `--stationary-start-s` 和 `--stationary-duration-s` 指定。
- `data_init` 导出的 `lidar.npz` 用于训练监督和独立评估。推理输入为雷达、电机角度、独立位姿、雷达配置和训练权重。
- 每次启动时从 `config_hdu/iwr1843.py` 读取雷达波形和阵元高度，从 `config_hdu/calibration/` 读取 ADC I/Q 定义和旋转安装外参。采集波形和电机 HOME 随产物保存，用于核对本次读取的硬件配置。[config.yaml](config.yaml) 设置位姿时钟、成像和训练参数，旧运行配置中的同名硬件字段以 `config_hdu` 为准。通道相位默认使用标称值，自定义配置可通过 `radar.channel_phase_deg` 指定各通道修正。`--imu-time-offset-s` 表示独立 IMU 时间戳相对雷达时钟超前的秒数。电机时间校正沿用预处理产物中的值。

## 训练与推理

在仓库根目录执行。成像和训练使用 PyTorch 环境。`CAPTURE` 指采集目录下的 `data_init/` 产物目录，`INDEPENDENT_IMU` 指独立惯性传感器的 NPZ。传入采集父目录时，命令会直接进入其中的 `data_init/`。`MOTOR_CORRECTION_DEG` 按所用电机标定设置，默认零。位姿估计、训练和成像共用这一数值。

```bash
python -m preparation estimate-poses --capture "$CAPTURE" --imu "$INDEPENDENT_IMU" \
  --translation planar --motor-angle-correction-deg "${MOTOR_CORRECTION_DEG:-0}" \
  --output outputs/preparation/poses.csv

python -m preparation sweeps --capture "$CAPTURE" --poses outputs/preparation/poses.csv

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

位姿估计使用毫米波原始回波、IMU 惯性数据和旋转雷达的电机角度记录。陀螺仪积分车体姿态，静止段用于重力对齐和估计零偏。距离 FFT 给出候选反射体，实测转轴与 HOME 外参用于补偿旋转相位。径向速度从候选回波的连续慢时间谱线取得，谱线必须经过候选峰两侧的有效时间窗。多个静止回波方向约束平台平移，IMU 加速度补充速度更新之间的短时变化。`planar` 固定世界系 Z 平移并补偿三轴姿态，`spatial` 要求三个平移方向都获得足够的雷达约束。速度观测中断超过一圈时报告中断并输出最长连续段。连续受约束段不足一圈时报告错误。

省略 `--checkpoint` 可运行信号处理基线。训练时加 `--geometry-only` 可关闭回波网络的散射特征输入，用于比较散射特征对轮廓增强的贡献。输出路径要求是新文件。`reconstruct` 的 `rf_amplitude` 按 `[方位, 俯仰, 距离]` 排列，三个轴和世界坐标变换随文件保存。可选 `echo` 输出按 `[帧, loop, Tx, Rx, ADC]` 保存已扣除固定杂波的复数 ADC。提供检查点时保存网络增强后的复数 ADC。振幅以 32768 归一化，并附带采样帧号、帧 ADC 中点和逐 chirp 采样中点。新格式检查点需用新版预处理重新训练。

`--fit-motor-angle` 从多个指定训练转圈拟合一个全局角度修正，推理从检查点读取这一固定参数。用同一检查点输出的 `baseline_rf_amplitude` 共用该修正，可隔离回波网络本身的贡献。角度偏差可能来自电机零位、时间偏移或安装参数。更换转轴或 HOME 标定时，需要重新验证旧检查点中的角度修正。

评估只读取已保存的 RF 和激光标签。同一误差容差用于距离和相邻方位边缘统计。边缘统计检查激光距离发生跃变的相邻方位是否在 RF 中保留了两个不同且方向正确的距离。它衡量的是边缘深度分离，具体相邻物体的实例分离需要物体标注。对泛化的评估应以独立采集为单位留出。

## 材质分类

每次成像同时保存原始雷达的 `scattering_*` 观测。法线由 mmNorm 的相干投影投票求得。相对幅度使用距离和近似的方向补偿，角扩展度反映当前孔径覆盖中的反射分布，文件另带观察角范围和可信度。它们是同一雷达配置下的相对散射特征，介电常数或绝对粗糙度需要另行标定。

材质标签 CSV 使用 `point_index,material` 两列。`point_index` 是对应 RF 文件 `scattering_xyz_world_m` 行号，从 0 开始。实际材质名由采集标注提供。各类至少需要两条覆盖和可信度达标的不同观测，实际使用需要跨物体和视角的标签。低覆盖、低投票比例和超出标定样本距离的观测返回 `unknown`。

```bash
python -m preparation train-material \
  --sample "$ANNOTATED_RF" "$MATERIAL_LABELS" --output outputs/preparation/material_model.npz

python -m preparation classify-material --rf outputs/preparation/rf_60.npz \
  --model outputs/preparation/material_model.npz --output outputs/preparation/material_60.npz
```
