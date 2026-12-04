"""两阶段未知区域预测。

阶段一（出口时刻）：
    目标离开 A 路口时，用走廊入口位姿作为终点、用路网距离/速度先验估计
    到达时间 T_est，立即解出一条完整的五次多项式。它不需要任何未来观测，
    用于（a）超时兜底，（b）低延迟模式下的即时输出。

阶段二（到达确认后）：
    目标在 B 路口被 JPDA 确认后，用真实的到达状态重解五次多项式。
    此时首尾边界都是已观测（<= 当前时刻）的数据，仍然严格因果。

两条曲线都在 Frenet 弧长坐标下求解：
    s(tau) 五次多项式，l(tau) 五次多项式（两端贴回车道，l1=0）。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import FRAME_DT, PredictionConfig
from .corridor import Corridor
from .quintic import evaluate, solve_quintic


@dataclass
class BoundaryState:
    """目标在某一时刻的运动状态（世界坐标）。"""

    timestamp: float
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=float)
    )

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=float).reshape(3)
        self.velocity = np.asarray(self.velocity, dtype=float).reshape(3)
        self.acceleration = np.asarray(
            self.acceleration, dtype=float
        ).reshape(3)


@dataclass
class ExitEvent:
    """目标离开某路口、进入未知区域的事件。"""

    track_id: str
    junction: int
    state: BoundaryState
    corridor_ids: List[str] = field(default_factory=list)
    feature: Optional[np.ndarray] = None
    category: str = "vehicle"


@dataclass
class ArrivalTrack:
    """目标在相邻路口被确认的新航迹（用首次出现时刻作为到达时刻）。"""

    track_id: str
    junction: int
    state: BoundaryState
    feature: Optional[np.ndarray] = None
    category: str = "vehicle"


@dataclass
class GapPrediction:
    """一段未知区域预测结果（世界坐标，按时间升序）。"""

    corridor_id: str
    stage: int  # 1 = 出口外推，2 = 到达锚定
    t_start: float
    t_end: float
    times: np.ndarray
    positions: np.ndarray  # (M, 3)
    velocities: np.ndarray  # (M, 3)
    s: np.ndarray
    lateral: np.ndarray
    track_id: str = ""
    category: str = "vehicle"

    def __len__(self) -> int:
        return int(self.times.size)


def _clamp(value: float, low: float, high: float) -> float:
    return float(min(max(value, low), high))


class GapPredictor:
    """在给定走廊上求解阶段一 / 阶段二的五次多项式。"""

    def __init__(
        self,
        corridors: Dict[str, Corridor],
        config: Optional[PredictionConfig] = None,
        frame_dt: float = FRAME_DT,
    ) -> None:
        self.corridors = dict(corridors)
        self.config = config or PredictionConfig()
        self.frame_dt = float(frame_dt)

    # ------------------------------------------------------------------
    # 内部实现
    # ------------------------------------------------------------------
    def _frenet(self, corr: Corridor, state: BoundaryState) -> Dict[str, float]:
        """把世界坐标状态投影到走廊的 (s, l) 坐标。

        同时记录目标中心 z 与走廊路面 z，用于预测时恢复目标高度
        （轨迹点通常是目标中心，而走廊采样的是路面）。
        """
        s, lateral = corr.project(state.position)
        pos, tangent, normal = corr.pose_at(s)
        vel = state.velocity[:2]
        acc = state.acceleration[:2]
        return {
            "s": float(s),
            "l": float(lateral),
            "vs": float(vel @ tangent),
            "vl": float(vel @ normal),
            "as": float(acc @ tangent),
            "al": float(acc @ normal),
            "z": float(state.position[2]),
            "ground_z": float(pos[2]),
        }

    def _fit(
        self,
        corr: Corridor,
        f0: Dict[str, float],
        f1: Dict[str, float],
        t0: float,
        t1: float,
        stage: int,
        track_id: str,
    ) -> GapPrediction:
        T = float(t1) - float(t0)
        if T <= 0.0:
            raise ValueError("预测时间跨度必须为正")

        a_max = self.config.max_acceleration
        s_coeffs = solve_quintic(
            f0["s"], f0["vs"], _clamp(f0["as"], -a_max, a_max),
            f1["s"], f1["vs"], _clamp(f1["as"], -a_max, a_max),
            T,
        )
        l_coeffs = solve_quintic(
            f0["l"], f0["vl"], _clamp(f0["al"], -a_max, a_max),
            f1["l"], f1["vl"], _clamp(f1["al"], -a_max, a_max),
            T,
        )

        n = max(2, int(np.ceil(T / self.frame_dt)) + 1)
        tau = np.linspace(0.0, 1.0, n)
        s, ds_dtau, _ = evaluate(s_coeffs, tau)
        lateral, dl_dtau, _ = evaluate(l_coeffs, tau)

        times = t0 + tau * T
        positions = corr.sample_positions(s, lateral)

        # 走廊 z 是路面高程；轨迹点通常是目标中心。用首尾状态的
        # 高度差恢复目标高度，阶段一没有终点状态时保持常数偏移。
        z0_offset = f0.get("z", 0.0) - f0.get("ground_z", 0.0)
        if "z" in f1 and "ground_z" in f1:
            z1_offset = f1["z"] - f1["ground_z"]
            positions[:, 2] += z0_offset + tau * (z1_offset - z0_offset)
        else:
            positions[:, 2] += z0_offset

        _, tangent, normal = corr.pose_at(s)
        vel_xy = (ds_dtau / T)[:, None] * tangent + (dl_dtau / T)[:, None] * normal
        velocities = np.zeros((n, 3), dtype=float)
        velocities[:, :2] = vel_xy
        if n >= 2:
            velocities[:, 2] = np.gradient(positions[:, 2], times)

        return GapPrediction(
            corridor_id=corr.corridor_id,
            stage=int(stage),
            t_start=float(t0),
            t_end=float(t1),
            times=times,
            positions=positions,
            velocities=velocities,
            s=np.asarray(s, dtype=float),
            lateral=np.asarray(lateral, dtype=float),
            track_id=str(track_id),
        )

    def predict_step(
        self,
        corr: Corridor,
        s: float,
        l: float,
        vs: float,
        vl: float,
        as_: float,
        al: float,
        entry_s: float,
    ) -> Tuple[float, float, float, float, float, float]:
        """从当前预测状态向前推进一步。

        以当前状态为起点、下一路口的检测边界为终点解一次五次多项式，
        只返回 ``rolling_dt`` 之后的状态。每帧重新解一次，不预设固定
        的预测时长。
        """
        dt = self.config.rolling_dt
        v_target = max(
            self.config.target_speed_ratio * corr.speed_limit, 1.0
        )
        remain = max(entry_s - s, 0.0)
        v_bar = max(0.5 * (max(vs, 0.0) + v_target), 0.5)
        T = max(remain / v_bar, dt)

        a_max = self.config.max_acceleration
        s_coeffs = solve_quintic(
            s, vs, _clamp(as_, -a_max, a_max),
            entry_s, v_target, 0.0, T,
        )
        l_coeffs = solve_quintic(
            l, vl, _clamp(al, -a_max, a_max),
            0.0, 0.0, 0.0, T,
        )
        tau = dt / T
        s_new, ds, dds = evaluate(s_coeffs, tau)
        l_new, dl, ddl = evaluate(l_coeffs, tau)
        return (
            float(s_new),
            float(l_new),
            float(ds) / T,
            float(dl) / T,
            float(dds) / (T * T),
            float(ddl) / (T * T),
        )
