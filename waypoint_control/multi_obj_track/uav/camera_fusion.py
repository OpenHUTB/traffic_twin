"""相机 2D 检测与 LiDAR 簇的轻量融合。

相机不直接提供 3D 位置；它只用于给 LiDAR 候选簇增加一个 2D 视锥/置信度
先验。3D 位置仍由点云簇的质心给出。YOLO 模型是可选项，未安装
`ultralytics` 或没有权重时不影响纯 LiDAR 基线。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    from . import config_uav as C
    from .saluki_frontend import Cluster
except ImportError:  # pragma: no cover
    import config_uav as C  # type: ignore
    from saluki_frontend import Cluster  # type: ignore


@dataclass
class Detection2D:
    bbox: np.ndarray  # [x1, y1, x2, y2]
    conf: float
    cls: int = 0
    label: str = ""


def load_camera_model(meta: dict) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    camera = meta.get("camera", {})
    K = np.asarray(camera.get("K", np.eye(3)), dtype=np.float64)
    # 旧版 sensor_meta 没有坐标帧标记，world_to_camera 是 CARLA 相机局部
    # 坐标（x 前、y 右、z 上），需要转换到针孔投影所需的光学坐标。
    optical = (
        camera.get("world_to_camera_frame")
        == "optical_x_right_y_down_z_forward"
    )
    if "world_to_camera" in camera:
        T_cam_world = np.asarray(camera["world_to_camera"], dtype=np.float64)
    elif "to_world" in camera:
        T_cam_world = np.linalg.inv(np.asarray(camera["to_world"], dtype=np.float64))
    else:
        T_cam_world = np.eye(4, dtype=np.float64)
    if not optical:
        T_cam_world = (
            np.asarray(C.CAMERA_LOCAL_TO_OPTICAL, dtype=np.float64) @ T_cam_world
        )
    width = int(camera.get("width", 1920))
    height = int(camera.get("height", 1080))
    return K, T_cam_world, (width, height)


def project_world_points(points: np.ndarray, T_cam_world: np.ndarray,
                         K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """把世界坐标点投影到像素坐标，返回 (uv, valid)。"""
    points = np.asarray(points, dtype=np.float64)
    if points.size == 0:
        return np.empty((0, 2), dtype=np.float64), np.zeros(0, dtype=bool)
    if points.ndim == 1:
        points = points.reshape(-1, 3)
    xyz = points[:, :3]
    homogeneous = np.concatenate(
        [xyz, np.ones((xyz.shape[0], 1), dtype=np.float64)], axis=1
    )
    cam = (np.asarray(T_cam_world, dtype=np.float64) @ homogeneous.T).T
    valid = cam[:, 2] > 1e-3
    uv = np.full((xyz.shape[0], 2), np.nan, dtype=np.float64)
    if np.any(valid):
        z = cam[valid, 2]
        uv[valid, 0] = K[0, 0] * cam[valid, 0] / z + K[0, 2]
        uv[valid, 1] = K[1, 1] * cam[valid, 1] / z + K[1, 2]
    return uv, valid


def cluster_image_bbox(cluster: Cluster,
                       T_cam_world: np.ndarray,
                       K: np.ndarray,
                       image_size: tuple[int, int],
                       min_pixel_size: float = 6.0) -> Optional[np.ndarray]:
    uv, valid = project_world_points(cluster.points[:, :3], T_cam_world, K)
    if not np.any(valid):
        return None
    uv = uv[valid]
    width, height = image_size
    inside = (
        (uv[:, 0] >= 0.0) & (uv[:, 0] < width)
        & (uv[:, 1] >= 0.0) & (uv[:, 1] < height)
    )
    if not np.any(inside):
        return None
    uv = uv[inside]
    bbox = np.array([
        float(np.min(uv[:, 0])), float(np.min(uv[:, 1])),
        float(np.max(uv[:, 0])), float(np.max(uv[:, 1])),
    ], dtype=np.float64)
    # 远距离无人机只有 3~5 个 LiDAR 点，投影后的点间距可能不足 1 像素。
    # 以框中心为基准扩展到最小像素尺寸，避免有效观测被判成空框。
    center_x = 0.5 * (bbox[0] + bbox[2])
    center_y = 0.5 * (bbox[1] + bbox[3])
    half_x = max(0.5 * (bbox[2] - bbox[0]), 0.5 * min_pixel_size)
    half_y = max(0.5 * (bbox[3] - bbox[1]), 0.5 * min_pixel_size)
    bbox = np.array([
        max(0.0, center_x - half_x),
        max(0.0, center_y - half_y),
        min(float(width - 1), center_x + half_x),
        min(float(height - 1), center_y + half_y),
    ], dtype=np.float64)
    if bbox[2] - bbox[0] < 1.0 or bbox[3] - bbox[1] < 1.0:
        return None
    return bbox


def iou_2d(box_a: np.ndarray, box_b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in box_b[:4]]
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def match_clusters_to_detections(clusters: list[Cluster],
                                 detections: list[Detection2D],
                                 T_cam_world: np.ndarray,
                                 K: np.ndarray,
                                 image_size: tuple[int, int],
                                 iou_threshold: float = 0.1,
                                 score_bonus: float = 1.0) -> None:
    """给每个簇写入最佳 2D 框/置信度；原地修改 cluster。"""
    for cluster in clusters:
        bbox = cluster_image_bbox(cluster, T_cam_world, K, image_size)
        if bbox is None or not detections:
            cluster.image_bbox = bbox
            cluster.camera_conf = 0.0
            continue

        best_det = None
        best_iou = 0.0
        for detection in detections:
            overlap = iou_2d(bbox, detection.bbox)
            if overlap > best_iou:
                best_iou = overlap
                best_det = detection
        if best_det is not None and best_iou >= iou_threshold:
            cluster.image_bbox = best_det.bbox.astype(np.float64)
            cluster.camera_conf = float(best_det.conf)
            cluster.score += score_bonus * float(best_det.conf) * best_iou
        else:
            cluster.image_bbox = bbox
            cluster.camera_conf = 0.0


class YoloDetector:
    """可选的 YOLO 2D 检测器；仅在 --use-camera 时实例化。"""

    def __init__(self, model_path: str, conf: float = 0.25,
                 allowed_labels: Optional[set[str]] = None,
                 device: Optional[str] = None):
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "未安装 ultralytics，无法启用相机 2D 检测；可先跑纯 LiDAR 基线。"
            ) from exc
        self.model = YOLO(model_path)
        self.conf = float(conf)
        self.device = device
        self.allowed_labels = allowed_labels

    def detect(self, image_path: str) -> list[Detection2D]:
        results = self.model(image_path, conf=self.conf, verbose=False,
                             device=self.device)
        detections: list[Detection2D] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            names = getattr(result, "names", {})
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confs = boxes.conf.detach().cpu().numpy()
            classes = boxes.cls.detach().cpu().numpy().astype(int)
            for bbox, conf, cls_id in zip(xyxy, confs, classes):
                label = str(names.get(int(cls_id), str(cls_id))) if isinstance(
                    names, dict) else str(cls_id)
                if self.allowed_labels is not None and label not in self.allowed_labels:
                    continue
                detections.append(Detection2D(
                    bbox=np.asarray(bbox, dtype=np.float64),
                    conf=float(conf),
                    cls=int(cls_id),
                    label=label,
                ))
        return detections
