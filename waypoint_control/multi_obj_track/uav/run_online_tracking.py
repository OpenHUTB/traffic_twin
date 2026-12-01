"""在线（因果）无人机跟踪入口。

流程：
    CausalFrameStream（逐帧，不读真值）
      -> preprocess（世界坐标/ROI/静态剔除）
      -> saluki 前端（DBSCAN + 逐帧评分）
      -> JPDA（递推状态估计）
      -> 保存 causal 轨迹

严格约束：当前帧只使用当前帧和过去帧；不做全轨迹评分、不做全局选轨、
不把未来帧/真值送入跟踪器。
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

try:
    from . import config_uav as C
    from .camera_fusion import YoloDetector, load_camera_model, match_clusters_to_detections
    from .causal_stream import CausalFrameStream, Frame
    from .io_utils import (
        ensure_dir,
        load_sensor_meta,
        save_json,
        save_tracks_mat,
    )
    from .preprocess import StaticMap, preprocess_frame
    from .saluki_frontend import (
        clusters_to_json,
        extract_clusters,
        measurement_from_cluster,
    )
    from .tracker_jpda import JPDA3D
except ImportError:  # pragma: no cover - 脚本直接运行
    import config_uav as C  # type: ignore
    from camera_fusion import (  # type: ignore
        YoloDetector, load_camera_model, match_clusters_to_detections,
    )
    from causal_stream import CausalFrameStream, Frame  # type: ignore
    from io_utils import (  # type: ignore
        ensure_dir, load_sensor_meta, save_json, save_tracks_mat,
    )
    from preprocess import StaticMap, preprocess_frame  # type: ignore
    from saluki_frontend import (  # type: ignore
        clusters_to_json, extract_clusters, measurement_from_cluster,
    )
    from tracker_jpda import JPDA3D  # type: ignore


def _feature_yaw(features: dict, velocity: np.ndarray) -> float:
    speed_xy = float(np.linalg.norm(velocity[:2]))
    if speed_xy > 0.2:
        return float(math.degrees(math.atan2(velocity[1], velocity[0])))
    return float(features.get("box_yaw", 0.0))


def _track_record(frame: Frame, track, cfg) -> dict:
    features = dict(track.last_features or {})
    yaw = _feature_yaw(features, track.velocity)
    observed_box_size = features.get("box_size", list(cfg.uav_size))
    observed = (
        track.last_observed_time is not None
        and abs(float(track.last_observed_time) - float(frame.timestamp)) < 1e-6
    )
    return {
        "frame": int(frame.index),
        "timestamp": float(frame.timestamp),
        "track_id": int(track.track_id),
        "x": float(track.position[0]),
        "y": float(track.position[1]),
        "z": float(track.position[2]),
        "vx": float(track.velocity[0]),
        "vy": float(track.velocity[1]),
        "vz": float(track.velocity[2]),
        "yaw": float(yaw),
        "score": float(track.score),
        "confirmed": bool(track.confirmed),
        "observed": bool(observed),
        "n_points": int(features.get("n_points", 0)) if observed else 0,
        "image_bbox": features.get("image_bbox") if observed else None,
        "box_center": [float(track.position[0]), float(track.position[1]),
                       float(track.position[2])],
        # 3D 框尺寸用 UAV 类别先验；观测到的簇包围盒尺寸单独保留。
        "box_size": [float(v) for v in cfg.uav_size],
        "observed_box_size": [float(v) for v in observed_box_size],
        "box_yaw": float(yaw),
        "camera_conf": (float(features.get("camera_conf", 0.0))
                        if observed else 0.0),
    }


def track_stream(frames: Iterable[Frame], meta: dict, cfg,
                 static_map: Optional[StaticMap] = None,
                 detector: Optional[YoloDetector] = None,
                 collect_measurements: bool = False,
                 include_tentative: bool = False,
                 progress_every: int = 0
                 ) -> tuple[list[dict], list[dict]]:
    """逐帧因果跟踪；返回 (track_records, measurement_records)。"""
    tracker = JPDA3D(cfg)
    prev_clusters = []
    records: list[dict] = []
    measurement_records: list[dict] = []
    camera_model = load_camera_model(meta) if meta.get("camera") else None
    frame_count = 0
    camera_error_reported = False

    for frame in frames:
        points = frame.load_points()
        world_points = preprocess_frame(points, meta, static_map, cfg)
        clusters = extract_clusters(world_points, cfg, prev_clusters=prev_clusters)

        # 即使没有 YOLO，也把 LiDAR 簇投影到当前帧图像，得到 2D 框。
        if camera_model is not None and clusters:
            K, T_cam_world, image_size = camera_model
            detections = []
            if detector is not None and frame.camera_path:
                try:
                    detections = detector.detect(frame.camera_path)
                except Exception as exc:
                    if not camera_error_reported:
                        print(f"[track] 相机检测失败，跳过融合：{exc}")
                        camera_error_reported = True
            match_clusters_to_detections(
                clusters, detections, T_cam_world, K, image_size
            )

        # 只保留当前帧达到量测门限的簇；阈值是当前帧分数，不看未来。
        clusters = [
            cluster for cluster in clusters
            if cluster.score >= float(cfg.measurement_score_threshold)
        ]
        measurements = [measurement_from_cluster(cluster, cfg)
                        for cluster in clusters]

        tracker.predict(frame.timestamp)
        tracker.update(measurements, frame.timestamp)

        for track in tracker.tracks:
            if include_tentative or track.confirmed:
                records.append(_track_record(frame, track, cfg))

        if collect_measurements:
            measurement_records.append({
                "frame": int(frame.index),
                "timestamp": float(frame.timestamp),
                "clusters": clusters_to_json(clusters),
            })

        prev_clusters = clusters
        frame_count += 1
        if progress_every and frame_count % progress_every == 0:
            print(f"[track] {frame_count} 帧，当前 track={len(tracker.tracks)}，"
                  f"已记录 {len(records)} 条")

    return records, measurement_records


def records_to_tracks(records: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for record in records:
        grouped[int(record["track_id"])].append(record)

    tracks = []
    for track_id, items in grouped.items():
        items.sort(key=lambda item: item["timestamp"])
        tracks.append({
            "track_id": int(track_id),
            "positions": np.asarray(
                [[item["x"], item["y"], item["z"]] for item in items],
                dtype=np.float64,
            ),
            "velocities": np.asarray(
                [[item["vx"], item["vy"], item["vz"]] for item in items],
                dtype=np.float64,
            ),
            "timestamps": np.asarray([item["timestamp"] for item in items],
                                    dtype=np.float64),
            "scores": np.asarray([item["score"] for item in items],
                                 dtype=np.float64),
            "confirmed": bool(items[-1].get("confirmed", False)),
        })
    tracks.sort(key=lambda item: item["track_id"])
    return tracks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="无人机在线因果跟踪")
    parser.add_argument("--data-dir", default=str(C.DATA_DIR))
    parser.add_argument("--output", default=None,
                        help="输出 .mat；默认 <data-dir>/results/uavTracks_causal.mat")
    parser.add_argument("--static-map", default=None,
                        help="静态图 .npz；默认 <data-dir>/static_map.npz")
    parser.add_argument("--no-static-map", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--include-tentative", action="store_true")
    parser.add_argument("--save-measurements", action="store_true")
    parser.add_argument("--progress-every", type=int, default=50)

    parser.add_argument("--voxel-size", type=float, default=C.VOXEL_SIZE)
    parser.add_argument("--dbscan-eps", type=float, default=C.DBSCAN_EPS)
    parser.add_argument("--dbscan-min-samples", type=int,
                        default=C.DBSCAN_MIN_SAMPLES)
    parser.add_argument("--measurement-score-threshold", type=float,
                        default=C.MEASUREMENT_SCORE_THRESHOLD)
    parser.add_argument("--pd", type=float, default=C.PD)
    parser.add_argument("--clutter-density", type=float,
                        default=C.CLUTTER_DENSITY)
    parser.add_argument("--gate-chi2", type=float, default=C.GATE_CHI2)
    parser.add_argument("--accel-std", type=float, default=C.ACCEL_STD)
    parser.add_argument("--initial-vel-std", type=float,
                        default=C.INITIAL_VEL_STD)
    parser.add_argument("--confirm-hits", type=int, default=C.CONFIRM_HITS)
    parser.add_argument("--delete-misses", type=int,
                        default=C.DELETE_MISSES)
    parser.add_argument("--track-score-threshold", type=float,
                        default=C.TRACK_SCORE_THRESHOLD)

    parser.add_argument("--use-camera", action="store_true",
                        help="启用 YOLO 2D 检测，给 LiDAR 簇增加融合分数")
    parser.add_argument("--yolo-model", default="yolov8n.pt")
    parser.add_argument("--yolo-conf", type=float, default=0.25)
    parser.add_argument("--yolo-classes", default="airplane,bird,kite,drone,uav",
                        help="逗号分隔的允许类别；空字符串表示不过滤")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_dir = Path(args.data_dir)
    meta = load_sensor_meta(data_dir)
    cfg = C.TrackingConfig()
    for name in (
        "voxel_size", "dbscan_eps", "dbscan_min_samples",
        "measurement_score_threshold", "pd", "clutter_density", "gate_chi2",
        "accel_std", "initial_vel_std", "confirm_hits", "delete_misses",
        "track_score_threshold",
    ):
        setattr(cfg, name, getattr(args, name))

    static_map = None
    if not args.no_static_map:
        static_path = Path(args.static_map) if args.static_map else (
            data_dir / "static_map.npz"
        )
        if static_path.exists():
            static_map = StaticMap.load(static_path)
            print(f"[track] 读取静态图 {static_path}（{static_map.keys.shape[0]} 体素）")
        else:
            scan_dir = data_dir / "static" / "lidar"
            if scan_dir.is_dir() and list(scan_dir.glob("*.npy")):
                lidar_to_world = np.asarray(
                    meta.get("lidar", {}).get("to_world", np.eye(4)),
                    dtype=np.float64,
                )
                print("[track] 构建静态图 ...")
                static_map = StaticMap.from_scan_dir(
                    scan_dir, lidar_to_world,
                    voxel_size=C.STATIC_MAP_VOXEL_SIZE,
                    min_occupancy=C.STATIC_MAP_MIN_OCCUPANCY,
                )
                ensure_dir(static_path.parent)
                static_map.save(static_path)
                print(f"[track] 静态图保存 {static_path}（"
                      f"{static_map.keys.shape[0]} 体素）")
            else:
                print("[track] 警告：没有静态图/静态扫描，跳过静态剔除")

    detector = None
    if args.use_camera:
        allowed = {item.strip() for item in args.yolo_classes.split(",")
                   if item.strip()} or None
        try:
            detector = YoloDetector(
                args.yolo_model, conf=args.yolo_conf, allowed_labels=allowed
            )
            print(f"[track] 启用相机 2D 检测：{args.yolo_model}")
        except Exception as exc:
            print(f"[track] 相机检测不可用，继续纯 LiDAR：{exc}")

    stream = CausalFrameStream(data_dir, max_frames=args.max_frames)
    print(f"[track] 数据目录={data_dir}，帧数上限={len(stream)}")
    start = time.time()
    records, measurement_records = track_stream(
        stream, meta, cfg, static_map=static_map, detector=detector,
        collect_measurements=args.save_measurements,
        include_tentative=args.include_tentative,
        progress_every=args.progress_every,
    )
    elapsed = time.time() - start

    tracks = records_to_tracks(records)
    output = (Path(args.output) if args.output else
              data_dir / "results" / "uavTracks_causal.mat")
    ensure_dir(output.parent)
    save_tracks_mat(output, tracks)

    records_path = output.parent / "uavTracks_causal_records.jsonl"
    with records_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, default=float) + "\n")

    if args.save_measurements:
        measurement_path = output.parent / "measurements.jsonl"
        with measurement_path.open("w", encoding="utf-8") as f:
            for record in measurement_records:
                f.write(json.dumps(record, ensure_ascii=False, default=float) + "\n")

    summary = {
        "data_dir": str(data_dir),
        "mat": str(output),
        "num_records": len(records),
        "num_tracks": len(tracks),
        "num_confirmed_tracks": sum(1 for track in tracks if track["confirmed"]),
        "track_lengths": [len(track["timestamps"]) for track in tracks],
        "runtime_seconds": float(elapsed),
        "records_per_second": float(len(records) / max(elapsed, 1e-6)),
        "config": cfg.as_dict(),
        "static_map": (str(args.static_map) if args.static_map else
                       (str(data_dir / "static_map.npz") if static_map else None)),
        "causal": True,
    }
    save_json(output.parent / "track_summary.json", summary)
    print(f"[track] 完成：{output}，tracks={len(tracks)}，"
          f"耗时 {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
