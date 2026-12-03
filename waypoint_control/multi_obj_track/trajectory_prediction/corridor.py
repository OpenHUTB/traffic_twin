"""路口间走廊（车道中心线）的几何表示。

走廊是 A 路口出口到 B 路口入口的一条三维折线，按弧长参数化。
未知区域预测与在线关联都只在这条折线上工作：

- 五次多项式在弧长 s 上求解，避免笛卡尔坐标下切弯；
- 横向偏移 l 用另一条五次多项式平滑回零，保证贴回车道；
- z 取走廊路面高程，不做首尾线性插值（baidutest2test 路面 z 为 43~63 m）。
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import numpy as np


@dataclass
class Corridor:
    """一条 A->B 的车道中心线走廊。"""

    corridor_id: str
    from_junction: int
    to_junction: int
    points: np.ndarray  # (N, 3) 世界坐标
    speed_limit: float = 13.9  # m/s

    s: np.ndarray = field(init=False, repr=False)
    tangents: np.ndarray = field(init=False, repr=False)
    normals: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        pts = np.asarray(self.points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 2:
            raise ValueError("走廊至少需要两个 (x, y, z) 点")

        # 去掉相邻重复点，避免弧长计算出现零长度段
        keep = np.ones(pts.shape[0], dtype=bool)
        keep[1:] = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1) > 1e-6
        pts = pts[keep]
        if pts.shape[0] < 2:
            raise ValueError("走廊去重后不足两个点")

        self.points = pts
        self.s = np.concatenate(
            ([0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        )

        tangent = np.gradient(pts[:, :2], axis=0)
        norm = np.linalg.norm(tangent, axis=1)
        norm[norm < 1e-9] = 1.0
        self.tangents = tangent / norm[:, None]
        self.normals = np.stack(
            [-self.tangents[:, 1], self.tangents[:, 0]], axis=1
        )  # 左法向

    @property
    def length(self) -> float:
        return float(self.s[-1])

    def project(self, position: np.ndarray) -> Tuple[float, float]:
        """把世界坐标点投影到走廊，返回 (弧长 s, 横向偏移 l)。

        l > 0 表示位于前进方向左侧。该投影对每个线段做最近点搜索，
        点数为几百~几千时每帧调用一次的开销可以忽略。
        """
        p = np.asarray(position, dtype=float).reshape(-1)[:2]
        a = self.points[:-1, :2]
        b = self.points[1:, :2]
        ab = b - a
        ap = p[None, :] - a
        denom = np.sum(ab * ab, axis=1)
        denom[denom < 1e-12] = 1e-12
        t = np.clip(np.sum(ap * ab, axis=1) / denom, 0.0, 1.0)
        proj = a + t[:, None] * ab
        dist = np.linalg.norm(proj - p[None, :], axis=1)
        idx = int(np.argmin(dist))

        seg_len = float(np.linalg.norm(ab[idx]))
        s = float(self.s[idx] + t[idx] * seg_len)
        cross = ab[idx, 0] * ap[idx, 1] - ab[idx, 1] * ap[idx, 0]
        lateral = float(np.sign(cross) * dist[idx])
        return s, lateral

    def pose_at(
        self, s: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """按弧长插值，返回 (位置(3,), 切向(2,), 左法向(2,))。

        s 可以是标量或数组；标量输入返回标量对应的三个向量。
        """
        scalar = np.isscalar(s)
        s_arr = np.atleast_1d(np.asarray(s, dtype=float))
        s_arr = np.clip(s_arr, 0.0, self.length)

        pos = np.stack(
            [np.interp(s_arr, self.s, self.points[:, k]) for k in range(3)],
            axis=1,
        )
        tx = np.interp(s_arr, self.s, self.tangents[:, 0])
        ty = np.interp(s_arr, self.s, self.tangents[:, 1])
        norm = np.hypot(tx, ty)
        norm[norm < 1e-9] = 1.0
        tang = np.stack([tx / norm, ty / norm], axis=1)
        nor = np.stack([-tang[:, 1], tang[:, 0]], axis=1)

        if scalar:
            return pos[0], tang[0], nor[0]
        return pos, tang, nor

    def sample_positions(self, s, lateral=0.0) -> np.ndarray:
        """按弧长 + 横向偏移生成世界坐标点，z 取走廊高程。"""
        scalar = np.isscalar(s)
        s_arr = np.atleast_1d(np.asarray(s, dtype=float))
        lat = np.broadcast_to(np.asarray(lateral, dtype=float), s_arr.shape)

        pos, _, nor = self.pose_at(s_arr)
        xy = pos[:, :2] + lat[:, None] * nor
        out = np.concatenate([xy, pos[:, 2:3]], axis=1)
        return out[0] if scalar else out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "corridor_id": self.corridor_id,
            "from_junction": int(self.from_junction),
            "to_junction": int(self.to_junction),
            "points": self.points.tolist(),
            "speed_limit": float(self.speed_limit),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Corridor":
        return cls(
            corridor_id=str(data["corridor_id"]),
            from_junction=int(data["from_junction"]),
            to_junction=int(data["to_junction"]),
            points=np.asarray(data["points"], dtype=float),
            speed_limit=float(data.get("speed_limit", 13.9)),
        )
