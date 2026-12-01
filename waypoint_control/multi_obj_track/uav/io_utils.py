"""数据读写：MAT 轨迹、真值 CSV、JSON、传感器 meta。"""

from __future__ import annotations

import bisect
import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
from scipy.io import loadmat, savemat


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _json_default(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def save_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=_json_default)


def load_sensor_meta(data_dir: str | Path) -> dict:
    data_dir = Path(data_dir)
    meta_path = data_dir / "sensor_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"找不到传感器 meta：{meta_path}")
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_tracks_mat(path: str | Path, tracks: Iterable[dict]) -> None:
    """把轨迹保存为 MATLAB cell/struct，字段与现有 replay_trajectory.py 兼容。"""
    path = Path(path)
    ensure_dir(path.parent)

    items = []
    for track in tracks:
        items.append({
            "TrackID": np.array([[int(track["track_id"])]], dtype=np.int32),
            "Positions": np.asarray(track["positions"], dtype=np.float64).reshape(-1, 3),
            "Timestamps": np.asarray(track["timestamps"], dtype=np.float64).reshape(-1),
            "Velocities": np.asarray(track.get("velocities", np.zeros((len(track["timestamps"]), 3))),
                                    dtype=np.float64).reshape(-1, 3),
            "Scores": np.asarray(track.get("scores", np.zeros(len(track["timestamps"]))),
                                 dtype=np.float64).reshape(-1),
            "Confirmed": np.array([[bool(track.get("confirmed", True))]], dtype=np.bool_),
        })

    if not items:
        # 空轨迹也保存成 1x0 cell，方便下游统一读取。
        arr = np.empty((1, 0), dtype=object)
    else:
        arr = np.empty((1, len(items)), dtype=object)
        for index, item in enumerate(items):
            arr[0, index] = item
    savemat(str(path), {"uavTracks": arr}, do_compression=True)


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    if hasattr(obj, name):
        return getattr(obj, name)
    if hasattr(obj, "_fieldnames") and name in obj._fieldnames:
        return getattr(obj, name)
    return default


def _as_scalar_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    arr = np.asarray(value).ravel()
    if arr.size == 0:
        return default
    return int(arr[0])


def _as_vector(value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    return np.asarray(arr, dtype=np.float64).reshape(-1)


def _as_positions(value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 3)
    elif arr.ndim == 2 and arr.shape[1] != 3 and arr.shape[0] == 3:
        arr = arr.T
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Positions 形状异常：{arr.shape}")
    return arr


def load_tracks_mat(path: str | Path) -> list[dict]:
    path = Path(path)
    data = loadmat(str(path), squeeze_me=True, struct_as_record=False)
    raw = data.get("uavTracks", data.get("tracks"))
    if raw is None:
        raise KeyError(f"{path} 中没有 uavTracks/tracks 字段")

    if isinstance(raw, np.ndarray):
        flat = raw.ravel()
    else:
        flat = [raw]

    tracks = []
    for obj in flat:
        if obj is None:
            continue
        try:
            positions = _as_positions(_field(obj, "Positions"))
        except Exception:
            continue
        timestamps = _as_vector(_field(obj, "Timestamps"))
        if timestamps.size != positions.shape[0]:
            # 有些旧 MAT 的 Timestamps 是 Nx1 或缺失，按 20 FPS 补。
            if timestamps.size == 0:
                timestamps = np.arange(positions.shape[0], dtype=np.float64) / 20.0
            else:
                raise ValueError(
                    f"TrackID={_as_scalar_int(_field(obj, 'TrackID'))} 的 "
                    f"Timestamps({timestamps.size}) 与 Positions({positions.shape[0]}) 不一致"
                )
        order = np.argsort(timestamps)
        positions = positions[order]
        timestamps = timestamps[order]

        velocities = _field(obj, "Velocities")
        if velocities is not None:
            try:
                velocities = _as_positions(velocities)
            except ValueError:
                velocities = None
        if velocities is None or velocities.shape[0] != positions.shape[0]:
            if (positions.shape[0] >= 2
                    and np.all(np.diff(timestamps) > 0)):
                velocities = np.gradient(positions, timestamps, axis=0)
            else:
                velocities = np.zeros_like(positions)
        else:
            velocities = velocities[order]

        scores = _field(obj, "Scores")
        if scores is not None:
            scores = _as_vector(scores)
        if scores is None or scores.size != timestamps.size:
            scores = np.zeros(timestamps.size, dtype=np.float64)
        else:
            scores = scores[order]

        confirmed = _field(obj, "Confirmed", True)
        tracks.append({
            "track_id": _as_scalar_int(_field(obj, "TrackID")),
            "positions": positions,
            "timestamps": timestamps,
            "velocities": velocities,
            "scores": scores,
            "confirmed": bool(_as_scalar_int(confirmed, 1)),
        })
    tracks.sort(key=lambda item: item["track_id"])
    return tracks


def read_truths_csv(path: str | Path) -> list[dict]:
    """读取真值 CSV，返回按时间排序的 list[dict]。"""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                timestamp = float(row.get("timestamp", row.get("sim_time", 0.0)))
                rows.append({
                    "frame": int(float(row.get("frame", len(rows)))),
                    "timestamp": timestamp,
                    "sim_time": float(row.get("sim_time", timestamp)),
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                    "z": float(row["z"]),
                    "vx": float(row.get("vx", 0.0)),
                    "vy": float(row.get("vy", 0.0)),
                    "vz": float(row.get("vz", 0.0)),
                    "yaw": float(row.get("yaw", 0.0)),
                    "pitch": float(row.get("pitch", 0.0)),
                    "roll": float(row.get("roll", 0.0)),
                })
            except (KeyError, TypeError, ValueError):
                continue
    rows.sort(key=lambda item: item["timestamp"])
    return rows


class TruthIndex:
    """按时间二分查找最近真值，供离线评估使用。"""

    def __init__(self, truths: list[dict]):
        self.truths = truths
        self.times = [item["timestamp"] for item in truths]

    def nearest(self, timestamp: float) -> Optional[dict]:
        if not self.truths:
            return None
        index = bisect.bisect_left(self.times, timestamp)
        candidates = []
        if index < len(self.times):
            candidates.append(index)
        if index > 0:
            candidates.append(index - 1)
        best = min(candidates, key=lambda i: abs(self.times[i] - timestamp))
        return self.truths[best]

    def position(self, timestamp: float) -> Optional[np.ndarray]:
        truth = self.nearest(timestamp)
        if truth is None:
            return None
        return np.array([truth["x"], truth["y"], truth["z"]], dtype=np.float64)


def write_csv_row(writer: csv.writer, row: dict) -> None:
    writer.writerow(row)


def compute_track_summary(tracks: list[dict]) -> dict:
    lengths = [len(track["timestamps"]) for track in tracks]
    return {
        "num_tracks": len(tracks),
        "num_confirmed": int(sum(1 for track in tracks if track.get("confirmed"))),
        "lengths": lengths,
        "total_samples": int(sum(lengths)),
    }
