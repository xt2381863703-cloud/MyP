# -*- coding: utf-8 -*-

# ================== 雷达配置（suradar_rotation.cfg、SURadarDataCapture.lua） ==================
''' 硬件参数 '''
CAPTURE_DEVICE = "DCA1000"
PACKET_DELAY_US = 25    # 采集卡发包延迟，单位为 μs
NUM_PROFILES = 1        # 两个 chirp 均使用 profile 0
NUM_TX = 2              # channelCfg 的 Tx 掩码为 5，启用 TX0 和 TX2
RX_CHANNELS = [0, 1, 2, 3]  # radar_config.yaml 中启用的物理 Rx 通道
NUM_RX = len(RX_CHANNELS)
ADC_SAMPLES = 256       # 每个 chirp 的 ADC 采样点数
LOOPS_PER_FRAME = 1     # 每帧 1 个 loop，含 2 个 chirp
PHYSICAL_TX_ORDER = [0, 2]  # 已启用的物理 Tx 索引
TX_ORDER = [0, 2]           # chirpCfg 的发射掩码依次为 1、4

ADC_START_TIME = 6e-6   # s
RX_GAIN = 30            # dB

PERIODICITY = 0.25      # ms, 帧周期 -> 4000 FPS
MAX_ANGLE_RANGE = 90    # aoaFovCfg 的单侧角度上限，单位为度

# 帧结构（radar_config.json、adc_data.json）
CHIRPS_PER_LOOP = len(TX_ORDER)
NUM_CHIRPS_PER_FRAME = CHIRPS_PER_LOOP * LOOPS_PER_FRAME
CHIRP_SIZE = NUM_RX * ADC_SAMPLES                # 单个 chirp 的复数采样点数
CHIRP_LOOP_SIZE = CHIRP_SIZE * CHIRPS_PER_LOOP   # 单个 loop 的复数采样点数
FRAME_SIZE = CHIRP_LOOP_SIZE * LOOPS_PER_FRAME   # 单帧复数采样点数
BYTES_PER_COMPLEX_SAMPLE = 4                     # 每个复数采样点占两个 16 位字
FRAME_BYTES = FRAME_SIZE * BYTES_PER_COMPLEX_SAMPLE

# 沿用单帧、不补零的处理约定
NUM_RANGE_BINS = ADC_SAMPLES
NUM_DOPPLER_BINS = LOOPS_PER_FRAME  # 每个 Tx 只有 1 个慢时间采样点

''' 物理参数 '''
# 77 GHz
START_FREQ = 77e9       # Hz, 起始频率
# 60.012 MHz/us
FREQ_SLOPE = 60.012e12  # Hz/s, 斜率
# 4400 ksps, 即 4.4 Msps
SAMPLE_RATE = 4.4e6     # Hz
C = 3e8                 # m/s, 光速
IDLE_TIME = 7e-6        # s
RAMP_END_TIME = 65e-6   # s
CHIRP_PERIOD = IDLE_TIME + RAMP_END_TIME  # s，帧内相邻 chirp 的起始时间间隔
FRAME_CAPTURE_TIME = NUM_CHIRPS_PER_FRAME * CHIRP_PERIOD  # s，帧内全部 chirp 的总时长
FRAME_PERIOD_S = PERIODICITY * 1e-3
TX_REPEAT_PERIOD = FRAME_PERIOD_S         # s，每帧每个 Tx 只发射一次
ADC_BYTES_PER_SECOND = FRAME_BYTES / FRAME_PERIOD_S  # 标称 ADC 数据率，不含 UDP 开销

''' 派生参数 '''
LAMBDA = C / START_FREQ  # m，起始频率对应的波长
# 距离分辨率:ΔR = c * fs / (2 * S * N)
RANGE_RESOLUTION = (C * SAMPLE_RATE) / (2 * FREQ_SLOPE * ADC_SAMPLES)
# 理论最大无模糊距离（m），cfarFovCfg 的距离筛选范围为 0.25 至 5.62 m
MAX_RANGE = (C * SAMPLE_RATE) / (2 * FREQ_SLOPE)
# 连续帧相位相干时，同一 Tx 跨帧采样的理论最大无模糊径向速度（m/s）
MAX_DOPPLER = LAMBDA / (4 * TX_REPEAT_PERIOD)

# 垂直安装，采集顺序从下方 TX0/RX0 到上方 TX2/RX3
VIRTUAL_TXRX_PAIRS = [[tx, rx] for tx in TX_ORDER for rx in RX_CHANNELS]

# 单帧没有水平阵元基线，方位孔径由旋转合成
AZIMUTH_VIRTUAL_INDICES = []
# 按 PanoRadar 的俯仰波束形成顺序，从上到下读取原始通道
ELEVATION_VIRTUAL_INDICES = list(reversed(range(len(VIRTUAL_TXRX_PAIRS))))
# 相邻垂直阵元配对，使用原始通道索引 [下, 上]
ELEVATION_VIRTUAL_PAIRS = [[i, i + 1] for i in range(len(VIRTUAL_TXRX_PAIRS) - 1)]

"""
雷达是否旋转，都不影响坐标系定义：前 y 正, 上 z 正, 右 x 正
旋转时 T1 不用

物理天线阵列:
                    T1
R0  R1  R2  R3  T0      T2

虚拟天线阵列:
                T1R0    T1R1    T1R2    T1R3
T0R0    T0R1    T0R2    T0R3    T2R0    T2R1    T2R2    T2R3

发射顺序 0 2 1, 虚拟天线顺序:
        8   9  10  11
0   1   2   3   4   5   6   7

发射顺序 0 1 2, 虚拟天线顺序:
        4   5   6   7
0   1   2   3   8   9   10   11
"""

# 安装高度：车顶与激光底面重合；以下高度均沿向上的 z 方向，非激光红点坐标
ROOF_HEIGHT_ABOVE_GROUND_M = 246e-3
# 用户标号 RX1–RX4 对应物理索引 R0–R3，TX1–TX3 对应 T0–T2（含未启用的 T1）
# 天线到车顶的距离
RX_HEIGHTS_ABOVE_ROOF_M = [
    280.859760e-3, 282.759807e-3, 284.659727e-3, 286.559774e-3,
]
TX_HEIGHTS_ABOVE_ROOF_M = [
    291.799540e-3, 295.599507e-3, 299.399601e-3,
]
# 天线到地面的距离
RX_HEIGHTS_ABOVE_GROUND_M = [
    ROOF_HEIGHT_ABOVE_GROUND_M + height_m for height_m in RX_HEIGHTS_ABOVE_ROOF_M
]
TX_HEIGHTS_ABOVE_GROUND_M = [
    ROOF_HEIGHT_ABOVE_GROUND_M + height_m for height_m in TX_HEIGHTS_ABOVE_ROOF_M
]

# 相邻物理 Rx 间距也是当前垂直虚拟阵列的间距
RX_SPACING_M = 1.9e-3

# 安装后相对坐标为 [x, z]（右为正，上为正），每个坐标单位为 RX_SPACING_M
RX_COORDS_L2 = [
    [0.0, 0.0],   # R0
    [0.0, 1.0],   # R1
    [0.0, 2.0],   # R2
    [0.0, 3.0],   # R3
]

# 按物理 Tx 索引保留坐标，只有 TX0 和 TX2 参与虚拟阵列
TX_COORDS_L2 = [
    [0.0, 0.0],   # T0
    [-1.0, 2.0],  # T1 未启用，位置沿用原布局
    [0.0, 4.0],   # T2
]

# 虚拟阵元坐标顺序与 VIRTUAL_TXRX_PAIRS 一致
VIRTUAL_COORDS_L2 = [
    [
        TX_COORDS_L2[tx][0] + RX_COORDS_L2[rx][0],
        TX_COORDS_L2[tx][1] + RX_COORDS_L2[rx][1],
    ]
    for tx, rx in VIRTUAL_TXRX_PAIRS
]
VIRTUAL_COORDS_M = [[x * RX_SPACING_M, z * RX_SPACING_M] for x, z in VIRTUAL_COORDS_L2]

# 不确定
#NUM_ANGLE_BINS = 64          # 离线角度 FFT 点数，采集配置未指定
#IGNORE_FIRST_RANGE_BINS = 4  # 沿用原值，近距离截断取决于距离窗和有效测距下限

# 单帧无法估计多普勒，跨帧相干性待验证，相干处理帧数待定
#DOPPLER_RESOLUTION = float("nan")
