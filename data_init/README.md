在仓库根目录使用 ROS1 环境运行。采集路径、对齐和位姿参数在 [config.yaml](config.yaml) 中设置。

```bash
/usr/bin/python3 -m data_init
```

程序在提取雷达和 JT128 内置 IMU 后计算位姿，保存为各采集提取目录下的 `poses.csv`。已提取的采集会复用已有产物，并补算缺失的位姿。已有位姿文件会保留。重新估计时可为本次提取设置新的 `output_dir`。默认的提取目录名为 `data_init`。

位姿采用平面平移，保留 IMU 估计的三维姿态。静止段相对于该组第一条 IMU 采样计时。默认使用提取的 `lidar_imu.npz`。如需使用独立 IMU，将文件放在对应采集的提取目录中，并通过 `pose_estimation.imu_filename` 指定文件名。文件须包含 `timestamp_ns`、`acceleration_body_m_s2`、`angular_velocity_body_rad_s` 和 `imu_origin_body_m`，并将 `sensor_source` 标为 `independent_imu`。

单独导出 ROS1 点云或 IMU 时，在 [ros_export/config.yaml](ros_export/config.yaml) 填写任务和路径。

```bash
/usr/bin/python3 -m data_init.ros_export
```
