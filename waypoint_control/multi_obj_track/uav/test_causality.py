"""因果性自检（不需要 CARLA）。

测试两件事：
1. 前缀一致性：只喂前 k 帧，前 k 帧输出必须和完整序列运行结果完全一致；
2. 未来扰动：把 k 之后的点云替换成随机噪声，前 k 帧输出不能变化。
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    from . import config_uav as C
    from .causal_stream import Frame
    from .run_online_tracking import track_stream
except ImportError:  # pragma: no cover
    import config_uav as C  # type: ignore
    from causal_stream import Frame  # type: ignore
    from run_online_tracking import track_stream  # type: ignore


def make_meta() -> dict:
    return {
        "map": "synthetic",
        "fps": 10.0,
        "dt": 0.1,
        "sensor": {
            "location": [0.0, 0.0, 0.0],
            "roof_z": 0.0,
            "yaw": 0.0,
            "pitch": 0.0,
        },
        "lidar": {
            "to_world": np.eye(4, dtype=np.float64).tolist(),
            "pitch": 0.0,
            "yaw": 0.0,
        },
        "camera": {
            "K": [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]],
            "to_world": np.eye(4, dtype=np.float64).tolist(),
            "width": 640,
            "height": 480,
        },
    }


def make_config():
    cfg = C.TrackingConfig()
    cfg.roi_min_range = 0.0
    cfg.roi_max_range = 100.0
    cfg.roi_min_height = 0.0
    cfg.roi_max_height = 100.0
    cfg.voxel_size = 0.2
    cfg.dbscan_eps = 2.0
    cfg.dbscan_min_samples = 2
    cfg.cluster_voxel_size = 0.5
    cfg.max_centroid_shift = 10.0
    cfg.measurement_score_threshold = -100.0
    cfg.track_score_threshold = -100.0
    cfg.measurement_floor_xy = 0.1
    cfg.measurement_floor_z = 0.1
    cfg.confirm_hits = 2
    cfg.delete_misses = 5
    cfg.accel_std = 2.0
    cfg.initial_vel_std = 3.0
    cfg.clutter_density = 1e-3
    return cfg


def make_frames(count: int = 30, seed: int = 7) -> list[Frame]:
    rng = np.random.default_rng(seed)
    frames = []
    for index in range(count):
        timestamp = index * 0.1
        center = np.array([10.0 + 0.7 * index, 2.0, 20.0])
        target = center + rng.normal(0.0, 0.08, size=(14, 3))
        # 两三个远离目标的孤立点，不应形成簇。
        noise = np.array([
            [0.0, 40.0, 5.0],
            [30.0, -20.0, 8.0],
            [-10.0, 10.0, 30.0],
        ])
        points = np.vstack([target, noise]).astype(np.float32)
        points = np.hstack([
            points,
            np.ones((points.shape[0], 1), dtype=np.float32),
        ])
        frames.append(Frame(
            index=index,
            timestamp=timestamp,
            sim_time=timestamp,
            lidar_path="",
            points=points,
        ))
    return frames


def _key(record: dict) -> tuple[int, int]:
    return int(record["frame"]), int(record["track_id"])


def _compare_records(prefix: list[dict], full: list[dict],
                     max_timestamp: float) -> None:
    prefix_by_key = {_key(record): record for record in prefix}
    full_by_key = {
        _key(record): record for record in full
        if float(record["timestamp"]) <= max_timestamp + 1e-9
    }
    assert set(prefix_by_key) == set(full_by_key), (
        f"前缀轨迹集合不一致：prefix={sorted(prefix_by_key)} "
        f"full={sorted(full_by_key)}"
    )
    for key in prefix_by_key:
        left = prefix_by_key[key]
        right = full_by_key[key]
        for field in ("x", "y", "z", "vx", "vy", "vz", "score"):
            assert math.isclose(float(left[field]), float(right[field]),
                                rel_tol=1e-12, abs_tol=1e-12), (
                f"{key} 字段 {field} 不一致：{left[field]} vs {right[field]}"
            )


def main() -> int:
    meta = make_meta()
    cfg = make_config()
    frames = make_frames(count=30)

    full_records, _ = track_stream(
        frames, meta, cfg, include_tentative=True
    )
    assert full_records, "完整序列没有产生任何轨迹"

    k = 18
    prefix_records, _ = track_stream(
        frames[:k], meta, cfg, include_tentative=True
    )
    max_timestamp = frames[k - 1].timestamp
    _compare_records(prefix_records, full_records, max_timestamp)
    print(f"[causality] 前缀一致性 PASS（前 {k} 帧，{len(prefix_records)} 条记录）")

    future_frames = copy.deepcopy(frames)
    rng = np.random.default_rng(99)
    for index in range(k, len(future_frames)):
        # 未来帧完全替换为随机点云，不能影响过去输出。
        future_frames[index].points = rng.uniform(
            low=[-50.0, -50.0, 0.0],
            high=[50.0, 50.0, 60.0],
            size=(30, 3),
        ).astype(np.float32)
    perturbed_records, _ = track_stream(
        future_frames, meta, cfg, include_tentative=True
    )
    _compare_records(prefix_records, perturbed_records, max_timestamp)
    print("[causality] 未来扰动 PASS（未来帧替换后前 k 帧输出不变）")
    print("[causality] ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
