"""点云预处理：LiDAR->世界、ROI、静态背景剔除、体素降采样。"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np

try:
    from . import config_uav as C
except ImportError:  # pragma: no cover
    import config_uav as C  # type: ignore


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """把 (N,3+) 点变换到世界坐标，保留额外列（如 intensity）。"""
    points = np.asarray(points, dtype=np.float64)
    if points.size == 0:
        return np.empty((0, points.shape[1] if points.ndim == 2 else 3), dtype=np.float64)
    if points.ndim == 1:
        points = points.reshape(-1, 3)
    xyz = points[:, :3]
    homogeneous = np.concatenate(
        [xyz, np.ones((xyz.shape[0], 1), dtype=np.float64)], axis=1
    )
    world = homogeneous @ np.asarray(matrix, dtype=np.float64).T
    out = points.copy()
    out[:, :3] = world[:, :3]
    return out


def voxel_keys(points: np.ndarray, voxel_size: float) -> np.ndarray:
    if voxel_size <= 0:
        raise ValueError("voxel_size 必须大于 0")
    points = np.asarray(points, dtype=np.float64)
    if points.ndim == 1:
        points = points.reshape(-1, 3)
    return np.floor(points[:, :3] / float(voxel_size)).astype(np.int64)


def hash_voxels(keys: np.ndarray) -> np.ndarray:
    """把整数体素坐标哈希成 int64，用于快速集合判断。"""
    keys = np.asarray(keys, dtype=np.int64)
    if keys.ndim == 1:
        keys = keys.reshape(-1, 3)
    x = keys[:, 0] * np.int64(73856093)
    y = keys[:, 1] * np.int64(19349663)
    z = keys[:, 2] * np.int64(83492791)
    return np.bitwise_xor(np.bitwise_xor(x, y), z)


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """体素内取均值；保留 intensity 列。"""
    points = np.asarray(points, dtype=np.float64)
    if points.size == 0:
        return points.astype(np.float32)
    if points.ndim == 1:
        points = points.reshape(-1, 3)

    keys = voxel_keys(points, voxel_size)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    n_unique = int(inverse.max()) + 1 if inverse.size else 0
    if n_unique == 0:
        return points.astype(np.float32)

    sums = np.zeros((n_unique, points.shape[1]), dtype=np.float64)
    np.add.at(sums, inverse, points)
    counts = np.bincount(inverse, minlength=n_unique).astype(np.float64)
    counts[counts == 0] = 1.0
    return (sums / counts[:, None]).astype(np.float32)


class StaticMap:
    """独立静态扫描得到的占用体素图。

    只使用采集前、无无人机时的静态帧；不使用测试序列的未来帧。
    """

    def __init__(self, keys: np.ndarray, voxel_size: float,
                 n_frames: int = 0, min_occupancy: float = 0.0):
        self.keys = np.asarray(keys, dtype=np.int64).reshape(-1, 3)
        self.voxel_size = float(voxel_size)
        self.n_frames = int(n_frames)
        self.min_occupancy = float(min_occupancy)

    @classmethod
    def from_scan_dir(cls,
                      scan_dir: str | Path,
                      lidar_to_world: np.ndarray,
                      voxel_size: float = C.STATIC_MAP_VOXEL_SIZE,
                      min_occupancy: float = C.STATIC_MAP_MIN_OCCUPANCY) -> "StaticMap":
        scan_dir = Path(scan_dir)
        files = sorted(scan_dir.glob("*.npy"))
        if not files:
            raise FileNotFoundError(f"静态扫描目录没有 .npy：{scan_dir}")

        counter: Counter = Counter()
        for path in files:
            points = np.load(path, allow_pickle=False)
            if points.size == 0:
                continue
            points_world = transform_points(points[:, :3], lidar_to_world)
            keys = voxel_keys(points_world, voxel_size)
            counter.update(map(tuple, keys.tolist()))

        threshold = max(1, int(math.ceil(min_occupancy * len(files))))
        keys = [key for key, count in counter.items() if count >= threshold]
        if not keys:
            keys_array = np.empty((0, 3), dtype=np.int64)
        else:
            keys_array = np.asarray(keys, dtype=np.int64)
        return cls(keys_array, voxel_size, n_frames=len(files),
                   min_occupancy=min_occupancy)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            keys=self.keys,
            voxel_size=np.array([self.voxel_size], dtype=np.float64),
            n_frames=np.array([self.n_frames], dtype=np.int64),
            min_occupancy=np.array([self.min_occupancy], dtype=np.float64),
        )

    @classmethod
    def load(cls, path: str | Path) -> "StaticMap":
        data = np.load(path, allow_pickle=False)
        return cls(
            keys=data["keys"],
            voxel_size=float(np.asarray(data["voxel_size"]).ravel()[0]),
            n_frames=int(np.asarray(data["n_frames"]).ravel()[0]),
            min_occupancy=float(np.asarray(data["min_occupancy"]).ravel()[0]),
        )

    def remove(self, points: np.ndarray,
               clearance_voxels: int = C.STATIC_MAP_CLEARANCE_VOXELS) -> np.ndarray:
        """删除落在静态体素及其邻域内的点；不修改输入。"""
        points = np.asarray(points)
        if points.size == 0 or self.keys.size == 0:
            return points
        if points.ndim == 1:
            points = points.reshape(-1, 3)

        keys = voxel_keys(points, self.voxel_size)
        occupied = hash_voxels(self.keys)
        mask = np.zeros(keys.shape[0], dtype=bool)
        radius = max(0, int(clearance_voxels))
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                for dz in range(-radius, radius + 1):
                    shifted = keys + np.array([dx, dy, dz], dtype=np.int64)
                    mask |= np.isin(hash_voxels(shifted), occupied)
        return points[~mask]


def preprocess_frame(points: np.ndarray,
                     meta: dict,
                     static_map: Optional[StaticMap],
                     cfg,
                     ) -> np.ndarray:
    """单帧预处理：世界坐标 -> ROI -> 静态剔除 -> 体素降采样。"""
    points = np.asarray(points)
    if points.size == 0:
        return np.empty((0, 3), dtype=np.float32)
    if points.ndim == 1:
        points = points.reshape(-1, 4 if points.size % 4 == 0 else 3)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"点云形状异常：{points.shape}")

    lidar_meta = meta.get("lidar", {})
    matrix = np.asarray(lidar_meta.get("to_world", np.eye(4)), dtype=np.float64)
    points_world = transform_points(points, matrix)

    sensor_meta = meta.get("sensor", {})
    sensor_xyz = np.asarray(sensor_meta.get("location", [0.0, 0.0, 0.0]),
                            dtype=np.float64)
    roof_z = float(sensor_meta.get("roof_z", sensor_xyz[2]))

    xy = points_world[:, :2]
    horizontal = np.linalg.norm(xy - sensor_xyz[:2], axis=1)
    relative_z = points_world[:, 2] - roof_z
    mask = (
        (horizontal >= cfg.roi_min_range)
        & (horizontal <= cfg.roi_max_range)
        & (relative_z >= cfg.roi_min_height)
        & (relative_z <= cfg.roi_max_height)
    )
    points_world = points_world[mask]

    if static_map is not None and points_world.size:
        points_world = static_map.remove(points_world)

    if points_world.size == 0:
        return np.empty((0, points.shape[1]), dtype=np.float32)
    return voxel_downsample(points_world, cfg.voxel_size)
