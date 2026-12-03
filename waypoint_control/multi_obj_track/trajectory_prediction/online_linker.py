"""跨路口匹配评分。

目标离开 A 后的逐帧预测由 rolling_gap.RollingGapManager 管理；
本模块只判断某个到达事件与某个出口事件是否匹配，并给出代价。

匹配代价：
    cost = w_f * (d_feat / threshold) + w_t * (|v_eff - v_prior| / v_prior)
其中 d_feat 为外观余弦距离，v_eff = 沿走廊弧长 / 行程时间。
"""

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from .config import (
    PredictionConfig,
    feature_threshold,
    is_person,
    speed_bounds,
)
from .corridor import Corridor
from .gap_predictor import ArrivalTrack, ExitEvent


@dataclass
class MatchResult:
    """一次成功的跨路口关联。"""

    exit_event: ExitEvent
    arrival: ArrivalTrack
    corridor: Corridor
    cost: float
    road_distance: float
    travel_time: float
    mean_speed: float


class OnlineJunctionLinker:
    """跨路口匹配评分器。"""

    def __init__(
        self,
        corridors: Dict[str, Corridor],
        config: Optional[PredictionConfig] = None,
    ) -> None:
        self.corridors = dict(corridors)
        self.config = config or PredictionConfig()

    # ------------------------------------------------------------------
    # 内部实现
    # ------------------------------------------------------------------
    def _score(
        self,
        event: ExitEvent,
        arrival: ArrivalTrack,
        corr: Corridor,
        now: float,
    ) -> Optional[MatchResult]:
        t0 = float(event.state.timestamp)
        t1 = float(arrival.state.timestamp)
        dt = t1 - t0

        # 因果性：到达必须晚于离开，且不能处理未来事件。
        # 匹配窗口不再用固定值，而是按走廊长度和最低速度自适应：
        # 长未知区域自动放宽，短未知区域自动收紧。
        v_min, v_max = speed_bounds(self.config, event.category)
        max_dt = corr.length / max(v_min, 1e-6) + self.config.wait_timeout
        if dt <= 0.0 or dt > max_dt:
            return None
        if t1 > now + 1e-9:
            return None

        # 类别一致性
        if is_person(event.category) != is_person(arrival.category):
            return None

        # 空间投影：两端都必须落在走廊附近
        s_e, l_e = corr.project(event.state.position)
        s_a, l_a = corr.project(arrival.state.position)
        if abs(l_e) > self.config.max_lateral_offset:
            return None
        if abs(l_a) > self.config.max_lateral_offset:
            return None

        # 实际点到走廊对应位置的距离。只用横向偏移时，落在走廊
        # 延长线上的点会被压到端点，横向偏移很小但沿路距离很大。
        pos_e_corr, tangent_e, _ = corr.pose_at(s_e)
        pos_a_corr, _, _ = corr.pose_at(s_a)
        if np.linalg.norm(
            event.state.position[:2] - pos_e_corr[:2]
        ) > self.config.max_projection_distance:
            return None
        if np.linalg.norm(
            arrival.state.position[:2] - pos_a_corr[:2]
        ) > self.config.max_projection_distance:
            return None

        # 方向门控：出口速度应与走廊切线大致同向
        v_exit = np.asarray(event.state.velocity[:2], dtype=float)
        speed_exit = float(np.linalg.norm(v_exit))
        if speed_exit > 0.5:
            cos_dir = float(v_exit @ tangent_e) / speed_exit
            if cos_dir < self.config.min_direction_cos:
                return None

        # 端点门控：出口点靠近走廊起点，到达点靠近走廊终点。
        # 短走廊（<100 m）不做端点门控：两个路口本身就很近，
        # 出口事件可能已经接近走廊末端，强行限制会误杀真实匹配。
        if corr.length >= 100.0:
            max_exit = min(
                self.config.max_exit_offset,
                self.config.endpoint_length_ratio * corr.length,
            )
            max_entry = min(
                self.config.max_entry_offset,
                self.config.endpoint_length_ratio * corr.length,
            )
            if s_e > max_exit:
                return None
            if corr.length - s_a > max_entry:
                return None

        road_distance = float(s_a - s_e)
        if road_distance <= 1.0:
            return None

        mean_speed = road_distance / dt
        if mean_speed < v_min or mean_speed > v_max:
            return None

        # 外观余弦距离；缺失特征时给中等惩罚，主要依赖时空约束
        threshold = feature_threshold(self.config, event.category)
        d_feat = self._feature_distance(
            event.feature, arrival.feature, threshold
        )
        if d_feat > threshold:
            return None

        v_prior = max(
            self.config.target_speed_ratio * corr.speed_limit, v_min
        )
        time_cost = min(abs(mean_speed - v_prior) / max(v_prior, 1e-6), 1.0)
        cost = (
            self.config.weight_feature * (d_feat / max(threshold, 1e-6))
            + self.config.weight_time * time_cost
        )

        return MatchResult(
            exit_event=event,
            arrival=arrival,
            corridor=corr,
            cost=float(cost),
            road_distance=road_distance,
            travel_time=float(dt),
            mean_speed=float(mean_speed),
        )

    @staticmethod
    def _feature_distance(
        feature_a: Optional[np.ndarray],
        feature_b: Optional[np.ndarray],
        threshold: float,
    ) -> float:
        if feature_a is None or feature_b is None:
            return 0.3 * threshold
        a = np.asarray(feature_a, dtype=float).reshape(-1)
        b = np.asarray(feature_b, dtype=float).reshape(-1)
        if a.size == 0 or a.size != b.size:
            return 0.3 * threshold
        norm = float(np.linalg.norm(a) * np.linalg.norm(b))
        if norm < 1e-12:
            return 0.3 * threshold
        cosine = float(np.dot(a, b) / norm)
        return float(np.clip(1.0 - cosine, 0.0, 2.0))
