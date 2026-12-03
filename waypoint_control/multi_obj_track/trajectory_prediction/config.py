"""相邻路口未知区域轨迹预测的配置与路口拓扑。

坐标系：CARLA 世界坐标（米），时间单位秒。
路口编号与 multi_obj_track/config.m、reID/Utils/linkIdentities.m 保持一致（1~5）。

说明：
- JUNCTION_CENTERS 取自 config.m 中各路口 TransformationMatrix 的平移量
  （即激光雷达安装位置，xy 视作路口中心）。
- ADJACENT_PAIRS 取自 linkIdentities.m 中的 roadPairs，仅用于在线候选筛选。
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

# 采集端 fixed_delta_seconds = 0.05，即 20 Hz
FRAME_DT = 0.05

# 城镇 -> {路口编号: (x, y)}
JUNCTION_CENTERS: Dict[str, Dict[int, Tuple[float, float]]] = {
    "Town10": {
        1: (-46.0, 21.0),
        2: (104.0, 21.0),
        3: (-106.0, 21.0),
        4: (-46.0, -61.0),
        5: (-46.0, 135.0),
    },
    "Town01": {
        1: (90.0, 59.0),
        2: (336.0, 197.0),
        3: (336.0, 328.0),
        4: (336.0, 59.0),
        5: (90.0, 197.0),
    },
    "HutbCarlaCity": {
        1: (-311.0, 7.65),
        2: (-47.0, -543.0),
        3: (434.0, -16.0),
        4: (417.0, -364.0),
        5: (375.0, -574.0),
    },
    "baidutest2test": {
        1: (82.0, 48.0),
        2: (2.0, 602.0),
        3: (837.0, 99.0),
        4: (-590.0, -198.0),
        5: (237.0, -508.0),
    },
}

# 城镇 -> 相邻路口对 (A, B)，A 的出口可通往 B
ADJACENT_PAIRS: Dict[str, List[Tuple[int, int]]] = {
    "Town10": [(1, 2), (1, 3), (1, 4), (1, 5), (2, 4), (2, 5), (3, 4), (3, 5)],
    "Town01": [(1, 4), (1, 5), (2, 3), (2, 4), (2, 5), (3, 5)],
    "HutbCarlaCity": [(1, 2), (1, 3), (2, 5), (3, 4), (4, 5)],
    "baidutest2test": [(1, 2), (1, 3), (1, 4), (1, 5), (2, 4), (3, 5), (4, 5)],
}


@dataclass
class PredictionConfig:
    """路口间未知区域轨迹预测的参数。"""

    # 预测轨迹到达下一路口检测边界后的等待阈值（秒）
    wait_timeout: float = 5.0
    # 逐帧预测的时间步（秒）
    rolling_dt: float = 0.05

    # 速度门限（m/s）
    vehicle_min_speed: float = 1.0
    vehicle_max_speed: float = 22.0
    person_min_speed: float = 0.3
    person_max_speed: float = 3.0

    # 外观余弦距离阈值（越小越严格）
    vehicle_feature_threshold: float = 0.35
    person_feature_threshold: float = 0.55

    # 匹配代价权重
    weight_feature: float = 0.6
    weight_time: float = 0.4

    # 五次多项式端点加速度限幅（m/s^2），避免有限差分噪声导致中段过冲
    max_acceleration: float = 1.0

    # 逐帧预测的目标速度取道路限速的比例
    target_speed_ratio: float = 0.75

    # 出口/到达点相对走廊的横向偏差门控（米）
    max_lateral_offset: float = 25.0

    # 跨路口匹配的方向与端点门控
    # 出口速度与走廊切线的余弦下限：1 完全同向，0 垂直，-1 反向
    min_direction_cos: float = 0.3
    # 出口点距走廊起点的最大弧长、到达点距走廊终点的最大弧长。
    # 出口事件通常在雷达有效范围边缘（Town10 约 40–55 m），阈值不能太小。
    max_exit_offset: float = 70.0
    max_entry_offset: float = 80.0
    # 端点门控还受走廊长度比例限制；短走廊（<100 m）跳过端点门控
    endpoint_length_ratio: float = 0.95
    # 目标点到走廊对应位置的实际直线距离上限（米）
    max_projection_distance: float = 20.0

    # 匹配代价接受阈值（归一化后约在 [0, 1]）
    max_match_cost: float = 1.0


def speed_bounds(config: PredictionConfig, category: str) -> Tuple[float, float]:
    """按目标类别返回速度门限。"""
    if is_person(category):
        return config.person_min_speed, config.person_max_speed
    return config.vehicle_min_speed, config.vehicle_max_speed


def feature_threshold(config: PredictionConfig, category: str) -> float:
    """按目标类别返回外观余弦距离阈值。"""
    if is_person(category):
        return config.person_feature_threshold
    return config.vehicle_feature_threshold


def is_person(category: str) -> bool:
    text = str(category).lower()
    return any(key in text for key in ("person", "pedestrian", "ped"))
