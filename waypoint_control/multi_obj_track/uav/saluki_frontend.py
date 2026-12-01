"""Saluki 前端：逐帧 DBSCAN + 密度/运动 IoU 评分 + 量测协方差。

这里只借鉴 saluki 的“逐帧候选量测生成”部分，不调用它的
`run_pipeline`/`score_tracks`/`fit_spline_trajectory`。在线跟踪器只接收
当前帧产生的 Cluster/Measurement，不会回溯整条 track。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.cluster import DBSCAN

try:
    from .preprocess import hash_voxels, voxel_keys
except ImportError:  # pragma: no cover
    from preprocess import hash_voxels, voxel_keys  # type: ignore


@dataclass
class Cluster:
    label: int
    points: np.ndarray
    centroid: np.ndarray
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    n_points: int
    density: float
    cov: np.ndarray
    pca_eigenvalues: np.ndarray
    pca_eigenvectors: np.ndarray
    score: float = 0.0
    motion_iou: float = 0.0
    image_bbox: Optional[np.ndarray] = None
    camera_conf: float = 0.0

    @property
    def size(self) -> np.ndarray:
        return self.bbox_max - self.bbox_min

    @property
    def diagonal(self) -> float:
        return float(np.linalg.norm(self.size))


@dataclass
class Measurement:
    z: np.ndarray
    R: np.ndarray
    score: float
    features: dict = field(default_factory=dict)


def cluster_density(points: np.ndarray, voxel_size: float) -> float:
    """点数 / 非空体素数，作为 saluki relative density 的简化。"""
    points = np.asarray(points)
    if points.size == 0:
        return 0.0
    keys = voxel_keys(points, voxel_size)
    unique = np.unique(keys, axis=0)
    return float(keys.shape[0] / max(unique.shape[0], 1))


def voxel_iou(points_a: np.ndarray, points_b: np.ndarray,
              voxel_size: float) -> float:
    if points_a.size == 0 or points_b.size == 0:
        return 0.0
    hashes_a = np.unique(hash_voxels(voxel_keys(points_a, voxel_size)))
    hashes_b = np.unique(hash_voxels(voxel_keys(points_b, voxel_size)))
    intersection = np.intersect1d(hashes_a, hashes_b, assume_unique=True).size
    union = np.union1d(hashes_a, hashes_b).size
    return float(intersection / union) if union else 0.0


def _nearest_previous(cluster: Cluster,
                      prev_clusters: list[Cluster],
                      max_shift: float) -> tuple[float, Optional[Cluster]]:
    best_distance = float("inf")
    best_cluster = None
    for previous in prev_clusters:
        distance = float(np.linalg.norm(cluster.centroid - previous.centroid))
        if distance < best_distance:
            best_distance = distance
            best_cluster = previous
    if best_distance > max_shift:
        return float(max_shift), None
    return best_distance, best_cluster


def _cluster_from_label(label: int, points: np.ndarray,
                        cfg, prev_clusters: list[Cluster],
                        global_density: float) -> Cluster:
    centroid = np.mean(points[:, :3], axis=0)
    bbox_min = np.min(points[:, :3], axis=0)
    bbox_max = np.max(points[:, :3], axis=0)

    if points.shape[0] >= 2:
        cov = np.cov(points[:, :3], rowvar=False, bias=True)
        cov = 0.5 * (cov + cov.T)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
    else:
        cov = np.zeros((3, 3), dtype=np.float64)
        eigenvalues = np.zeros(3, dtype=np.float64)
        eigenvectors = np.eye(3, dtype=np.float64)

    density = cluster_density(points, cfg.cluster_voxel_size)
    relative_density = density / max(global_density, 1e-6)
    density_term = math.log1p(max(relative_density, 0.0))

    cluster = Cluster(
        label=label,
        points=points,
        centroid=centroid,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        n_points=int(points.shape[0]),
        density=density,
        cov=cov,
        pca_eigenvalues=eigenvalues,
        pca_eigenvectors=eigenvectors,
    )

    _, previous = _nearest_previous(cluster, prev_clusters, cfg.max_centroid_shift)
    if previous is None:
        motion_iou = 0.5  # 新目标：给中性运动分，不奖励也不惩罚
    else:
        motion_iou = voxel_iou(points, previous.points, cfg.cluster_voxel_size)

    cluster.motion_iou = float(motion_iou)
    motion_term = -math.log(max(motion_iou, 0.05))
    cluster.score = float(density_term + cfg.score_lambda_motion * motion_term)
    return cluster


def extract_clusters(points: np.ndarray, cfg,
                     prev_clusters: Optional[list[Cluster]] = None,
                     ) -> list[Cluster]:
    """对当前帧点云做 DBSCAN，返回按分数降序排列的候选簇。"""
    points = np.asarray(points)
    if points.size == 0 or points.shape[0] < cfg.dbscan_min_samples:
        return []
    if points.ndim == 1:
        points = points.reshape(-1, 3)
    if points.shape[1] > 3:
        points = points[:, :4]  # 保留 intensity 方便后续调参
    else:
        points = points[:, :3]

    labels = DBSCAN(
        eps=float(cfg.dbscan_eps),
        min_samples=int(cfg.dbscan_min_samples),
        algorithm="auto",
    ).fit_predict(points[:, :3])

    unique_labels = [label for label in np.unique(labels) if label >= 0]
    if not unique_labels:
        return []

    global_density = cluster_density(points, cfg.cluster_voxel_size)
    previous = prev_clusters or []
    clusters = []
    for label in unique_labels:
        cluster_points = points[labels == label]
        if cluster_points.shape[0] < cfg.dbscan_min_samples:
            continue
        clusters.append(_cluster_from_label(
            int(label), cluster_points, cfg, previous, global_density
        ))
    clusters.sort(key=lambda item: item.score, reverse=True)
    return clusters


def estimate_covariance(cluster: Cluster, cfg) -> np.ndarray:
    """量测协方差：簇内协方差 + 稀疏点云下限。"""
    cov = np.asarray(cluster.cov, dtype=np.float64).copy()
    if cov.shape != (3, 3) or not np.all(np.isfinite(cov)):
        cov = np.zeros((3, 3), dtype=np.float64)
    cov[0, 0] += cfg.measurement_floor_xy ** 2
    cov[1, 1] += cfg.measurement_floor_xy ** 2
    cov[2, 2] += cfg.measurement_floor_z ** 2
    return 0.5 * (cov + cov.T) + np.eye(3) * 1e-6


def estimate_3d_box(cluster: Cluster, cfg) -> dict:
    """从簇的包围盒/主成分估计一个 3D 框；跟踪输出时 yaw 会用速度修正。"""
    size = cluster.size.copy()
    # 稀疏点云可能只打到无人机一部分，限制在合理范围。
    size = np.clip(size, np.array([0.3, 0.3, 0.2], dtype=np.float64),
                   np.array([5.0, 5.0, 3.0], dtype=np.float64))

    yaw = 0.0
    eigenvalues = np.asarray(cluster.pca_eigenvalues, dtype=np.float64)
    eigenvectors = np.asarray(cluster.pca_eigenvectors, dtype=np.float64)
    if eigenvalues.size == 3 and eigenvalues[-1] > 1e-6:
        principal = eigenvectors[:, -1]
        if math.hypot(principal[0], principal[1]) > 1e-6:
            yaw = math.degrees(math.atan2(principal[1], principal[0]))

    return {
        "center": cluster.centroid.astype(np.float64),
        "size": size,
        "yaw": float(yaw),
    }


def measurement_from_cluster(cluster: Cluster, cfg) -> Measurement:
    box = estimate_3d_box(cluster, cfg)
    return Measurement(
        z=cluster.centroid.astype(np.float64),
        R=estimate_covariance(cluster, cfg),
        score=float(cluster.score),
        features={
            "n_points": int(cluster.n_points),
            "density": float(cluster.density),
            "motion_iou": float(cluster.motion_iou),
            "bbox_min": cluster.bbox_min.tolist(),
            "bbox_max": cluster.bbox_max.tolist(),
            "box_center": box["center"].tolist(),
            "box_size": box["size"].tolist(),
            "box_yaw": float(box["yaw"]),
            "image_bbox": (cluster.image_bbox.tolist()
                           if cluster.image_bbox is not None else None),
            "camera_conf": float(cluster.camera_conf),
        },
    )


def clusters_to_json(clusters: list[Cluster]) -> list[dict]:
    payload = []
    for cluster in clusters:
        payload.append({
            "label": int(cluster.label),
            "centroid": cluster.centroid.tolist(),
            "bbox_min": cluster.bbox_min.tolist(),
            "bbox_max": cluster.bbox_max.tolist(),
            "n_points": int(cluster.n_points),
            "density": float(cluster.density),
            "motion_iou": float(cluster.motion_iou),
            "score": float(cluster.score),
            "image_bbox": (cluster.image_bbox.tolist()
                           if cluster.image_bbox is not None else None),
            "camera_conf": float(cluster.camera_conf),
        })
    return payload
