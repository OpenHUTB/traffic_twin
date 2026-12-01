"""无人机采集/跟踪/复现的公共配置。

约定：
- 地图：Town01_Opt；
- 天气：晴天；
- 采集：20 FPS，500 帧，与路口/公园场景一致；
- 传感器：屋顶 LiDAR（上仰）+ 窄视场 RGB 相机；
- 目标：HUTB 内嵌 AirSim 多旋翼 `airsim.drone`（`Drone1`）。采集时
  用 `simSetVehiclePose` 逐帧把真实无人机 actor 设置到解析航迹上，
  真值读取 CARLA actor 的实际位姿；不使用车辆占位 actor。

AirSim 客户端需要与 HUTB 匹配的 `pyapi310` 和纯 Python msgpack 栈，
详见 uav/README.md。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

# 单次采集的数据根目录。collect_data_uav.py 默认写到这里；跟踪/复现脚本
# 默认从这里读。
DATA_DIR = BASE_DIR / "data" / "Town01_Opt" / "sunny"

# ---------------------------------------------------------------------------
# CARLA / 采集
# ---------------------------------------------------------------------------
MAP_NAME = "Town01_Opt"
WEATHER_NAME = "sunny"
CARLA_HOST = "127.0.0.1"
CARLA_PORT = 2000

# HUTB 内嵌 AirSim 多旋翼。AirSim 与 CARLA 同时监听，RPC 端口默认 41451。
AIRSIM_HOST = "127.0.0.1"
AIRSIM_PORT = 41451
AIRSIM_VEHICLE_NAME = "Drone1"
AIRSIM_DRONE_ACTOR_TYPE = "airsim.drone"
AIRSIM_CONNECT_TIMEOUT = 60.0

FPS = 20.0
DT = 1.0 / FPS
NUM_FRAMES = 500
STATIC_FRAMES = 20  # 无无人机静态背景帧，用于建静态图

# LiDAR：64 线、200 m、20 Hz。屋顶部署，pitch 为正表示上仰。
LIDAR_ATTRS = {
    "channels": "64",
    "range": "200",
    "points_per_second": "2400000",
    "rotation_frequency": str(FPS),
    # pitch=25 上仰；上视场到 45° 可覆盖起飞后较高的目标。
    "upper_fov": "45",
    "lower_fov": "-25",
    "dropoff_general_rate": "0.0",
    "dropoff_intensity_limit": "0.0",
    "dropoff_zero_intensity": "0.0",
}

LIDAR_PITCH = 25.0

# 相机：1920x1080、75 度水平视场；pitch 45 度上仰，偏航向航迹一侧偏 20 度。
# 无人机相对传感器的仰角约 25~66 度、方位角 0~42 度，上述参数可完整覆盖。
# 不设 sensor_tick：采集节奏完全由 synchronous_mode + fixed_delta_seconds
# 控制，否则 HUTB 下会隔帧丢数据。
CAMERA_ATTRS = {
    "image_size_x": "1920",
    "image_size_y": "1080",
    "fov": "75",
}
CAMERA_PITCH = 45.0
CAMERA_YAW_OFFSET = 20.0
CAMERA_HEIGHT_OFFSET = 0.25  # 相机略高于 LiDAR，减少遮挡

# CARLA 相机局部坐标是 x 前、y 右、z 上（左手系），而针孔投影需要
# x 右、y 下、z 前。该矩阵把 CARLA 相机坐标转换到光学坐标。
CAMERA_LOCAL_TO_OPTICAL = (
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, -1.0, 0.0),
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)

# AirSim `airsim.drone` 的 CARLA bounding_box 实测尺寸（米）：
# 半长 0.4908/0.4908/0.1465 -> 全尺寸约 0.98 x 0.98 x 0.30。
# 该尺寸用于 3D 框输出，不参与检测；实际采集时也会从 actor 读取并写入 meta。
UAV_SIZE = (0.98, 0.98, 0.30)

# 轨迹：5 s 起飞，之后 20 s 平滑机动（500 帧 = 25 s）。
TAKEOFF_TIME = 5.0
CRUISE_HEIGHT = 35.0
TAKEOFF_FORWARD_OFFSET = 3.0
TAKEOFF_CLIMB_OFFSET = 1.2

# ---------------------------------------------------------------------------
# ROI / 预处理
# ---------------------------------------------------------------------------
# LiDAR 点先转到世界坐标，再按“相对屋顶高度 + 距传感器水平距离”裁剪。
ROI_MIN_RANGE = 2.0
ROI_MAX_RANGE = 220.0
ROI_MIN_HEIGHT = 0.5
ROI_MAX_HEIGHT = 120.0
VOXEL_SIZE = 0.4

STATIC_MAP_VOXEL_SIZE = 0.6
STATIC_MAP_MIN_OCCUPANCY = 0.6
STATIC_MAP_CLEARANCE_VOXELS = 1

# ---------------------------------------------------------------------------
# 聚类 / 评分（saluki 前端）
# ---------------------------------------------------------------------------
DBSCAN_EPS = 1.8
# 真实 `airsim.drone` 约 1 m 宽，远距离回波经 0.4 m 体素降采样后可能只剩
# 1 个点。静态体素图已经剔除背景；在该数据集上 min_samples=1 每帧最多
# 只有 1 个候选簇，不会引入额外杂波，因此允许单点簇，减少漏检。
DBSCAN_MIN_SAMPLES = 1
CLUSTER_VOXEL_SIZE = 0.5
MAX_CENTROID_SHIFT = 8.0
SCORE_LAMBDA_MOTION = 0.8
MEASUREMENT_SCORE_THRESHOLD = -2.0

# 量测协方差下限：远距离点云稀疏，避免滤波器过度自信。
MEASUREMENT_FLOOR_XY = 0.35
MEASUREMENT_FLOOR_Z = 0.50

# ---------------------------------------------------------------------------
# JPDA 跟踪
# ---------------------------------------------------------------------------
PD = 0.85
CLUTTER_DENSITY = 1.0e-3
GATE_CHI2 = 11.34  # 3 自由度、99% 门限
ACCEL_STD = 3.0
INITIAL_VEL_STD = 5.0
CONFIRM_HITS = 3
# 远处小型无人机的 LiDAR 回波只有 3~5 个点，会间歇性漏检；允许连续
# 丢失 1.5 s（30 帧），让匀速模型在漏检期间继续外推，避免 ID 切换。
DELETE_MISSES = 30
MAX_TRACKS = 10
TRACK_SCORE_THRESHOLD = -1.0
BIRTH_ASSOC_THRESHOLD = 0.25
MAX_JPDA_TRACKS = 5
MAX_JPDA_MEAS = 8
MAX_JPDA_EVENTS = 20000


@dataclass
class TrackingConfig:
    """在线跟踪参数。CLI 可以覆盖其中一部分。"""

    # 预处理
    voxel_size: float = VOXEL_SIZE
    roi_min_range: float = ROI_MIN_RANGE
    roi_max_range: float = ROI_MAX_RANGE
    roi_min_height: float = ROI_MIN_HEIGHT
    roi_max_height: float = ROI_MAX_HEIGHT

    # 聚类
    dbscan_eps: float = DBSCAN_EPS
    dbscan_min_samples: int = DBSCAN_MIN_SAMPLES
    cluster_voxel_size: float = CLUSTER_VOXEL_SIZE
    max_centroid_shift: float = MAX_CENTROID_SHIFT
    score_lambda_motion: float = SCORE_LAMBDA_MOTION
    measurement_score_threshold: float = MEASUREMENT_SCORE_THRESHOLD
    measurement_floor_xy: float = MEASUREMENT_FLOOR_XY
    measurement_floor_z: float = MEASUREMENT_FLOOR_Z

    # JPDA
    pd: float = PD
    clutter_density: float = CLUTTER_DENSITY
    gate_chi2: float = GATE_CHI2
    accel_std: float = ACCEL_STD
    initial_vel_std: float = INITIAL_VEL_STD
    confirm_hits: int = CONFIRM_HITS
    delete_misses: int = DELETE_MISSES
    max_tracks: int = MAX_TRACKS
    track_score_threshold: float = TRACK_SCORE_THRESHOLD
    birth_assoc_threshold: float = BIRTH_ASSOC_THRESHOLD
    max_jpda_tracks: int = MAX_JPDA_TRACKS
    max_jpda_meas: int = MAX_JPDA_MEAS
    max_jpda_events: int = MAX_JPDA_EVENTS

    # 输出
    uav_size: tuple[float, float, float] = UAV_SIZE

    def as_dict(self) -> dict:
        """转为可写入 JSON 的 dict。"""
        return {
            key: (list(value) if isinstance(value, tuple) else value)
            for key, value in self.__dict__.items()
        }


# 晴天：无云、无雨、无雾，太阳高度 60 度。
SUNNY_WEATHER = {
    "cloudiness": 0.0,
    "precipitation": 0.0,
    "precipitation_deposits": 0.0,
    "wind_intensity": 2.0,
    "sun_azimuth_angle": 45.0,
    "sun_altitude_angle": 60.0,
    "fog_density": 0.0,
    "fog_distance": 0.0,
    "fog_falloff": 0.0,
    "wetness": 0.0,
    "scattering_intensity": 1.0,
    "mie_scattering_scale": 0.03,
    "rayleigh_scattering_scale": 0.0331,
    "dust_storm": 0.0,
}
