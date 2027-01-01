在仓库根目录使用 ROS1 环境运行预处理：

```bash
/usr/bin/python3 -m data_init
```

也可直接执行 `./data_init/__main__.py`。

- `pipeline.py` 读取配置、调度采集处理并提交输出。
- `radar.py`、`sweeps.py` 和 `radar_bundle.py` 负责读取雷达帧、选取完整圈和写入雷达产物。
- `bag_processing.py` 负责裁剪 ROS bag 并建立跨传感器时间索引。`ros_export/` 负责点云和 IMU 导出，默认外参位于仓库根目录的 `config_hdu/calibration/sensor_extrinsics.yaml`。

配置中的 `input_dir` 指向新格式采集目录或其父目录。原始输入包括 `adc_data_Raw_*.bin`、`radar_config.yaml`、`radar_frames.csv` 和电机时钟及事件记录。每次启动时读取 `config_hdu/iwr1843.py` 和 `config_hdu/calibration/`，核对帧结构、波形和电机 HOME。程序根据配对的 I、S 事件和电机角度轨迹选择稳态完整 HOME 圈，按雷达 ADC 中点对齐其他传感器。`rotation` 配置圈周期容差、电机时钟校正量和允许的最大电机采样间隙。应用更新后的外参重新导出点云或 IMU 时，使用新的 `output_dir` 生成独立产物。

- `preparation_data.bag` 保留原始消息和 bag 记录时间，IMU 保留首圈前的初始化段。
- `preparation_data.bin` 按顺序复制保留帧的原始 ADC 字节。首尾残圈、非稳态段和其他未入选帧不会写入导出文件。
- `preparation_alignment.jsonl` 首行记录圈界、时间来源和校正量。每行的 `byte_offset` 指向同目录的新 BIN，`source_byte_offset` 指向原始 BIN。点云按扫描时间覆盖关联，IMU 用帧间时间区间关联，视觉按采集时间做有最大时差限制的最近邻匹配。
- `radar_frames.csv` 与新 BIN 逐行对应，`adc_data.json` 保存完整圈界和电机时间校正。电机角度轨迹、D/I 事件和电机时间表保留所选时间窗及两侧的必要锚点。采集时钟拟合报告和雷达波形配置随产物保存。
- 选择激光和激光 IMU 话题时，输出还包含已按保留圈筛选的 `lidar.npz`，以及含初始化段的 `lidar_imu.npz`。视觉消息保存在裁剪的 bag 中。后续可将此目录传给 `python -m preparation reconstruct` 的 `--capture` 参数。
- `timing` 中的偏移单位为秒。`null` 表示尚未标定。JT128 IMU 以点云包尾时间估计采样时间，并应用已标定的激光时钟偏移和 IMU 延迟。

若只需从 bag 单独导出传感器数据，可用 `/usr/bin/python3 -m data_init.ros_export lidar` 或 `/usr/bin/python3 -m data_init.ros_export imu`。
