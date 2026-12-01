"""离线评估：在线 causal 轨迹 vs 无人机真值。

评估本身是离线的，可以使用完整真值；它不回写跟踪结果。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np

try:
    from . import config_uav as C
    from .camera_fusion import load_camera_model, project_world_points
    from .io_utils import (
        TruthIndex,
        ensure_dir,
        load_sensor_meta,
        load_tracks_mat,
        read_truths_csv,
        save_json,
    )
except ImportError:  # pragma: no cover
    import config_uav as C  # type: ignore
    from camera_fusion import load_camera_model, project_world_points  # type: ignore
    from io_utils import (  # type: ignore
        TruthIndex, ensure_dir, load_sensor_meta, load_tracks_mat,
        read_truths_csv, save_json,
    )


def _stats(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "rmse": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "mean": float(np.mean(array)),
        "rmse": float(np.sqrt(np.mean(np.square(array)))),
        "max": float(np.max(array)),
    }


def _image_2d_metrics(data_dir: Path,
                      truth_index: TruthIndex) -> Optional[dict]:
    """用离线真值投影检查 2D 框中心；只评估记录中已有的 image_bbox。"""
    records_path = data_dir / "results" / "uavTracks_causal_records.jsonl"
    meta_path = data_dir / "sensor_meta.json"
    if not records_path.exists() or not meta_path.exists():
        return None
    meta = load_sensor_meta(data_dir)
    if "camera" not in meta:
        return None
    K, T_cam_world, (width, height) = load_camera_model(meta)

    num_observed = 0
    num_with_bbox = 0
    center_errors = []
    with records_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("observed"):
                num_observed += 1
            bbox = record.get("image_bbox")
            if not bbox:
                continue
            truth = truth_index.position(float(record["timestamp"]))
            if truth is None:
                continue
            uv, valid = project_world_points(truth.reshape(1, 3),
                                             T_cam_world, K)
            if not valid[0]:
                continue
            u, v = float(uv[0, 0]), float(uv[0, 1])
            if not (0.0 <= u < width and 0.0 <= v < height):
                continue
            num_with_bbox += 1
            bbox = np.asarray(bbox, dtype=np.float64)
            center_u = 0.5 * (bbox[0] + bbox[2])
            center_v = 0.5 * (bbox[1] + bbox[3])
            center_errors.append(
                float(np.hypot(center_u - u, center_v - v))
            )
    return {
        "records_observed": int(num_observed),
        "boxes_checked": int(num_with_bbox),
        "center_error_px": _stats(center_errors),
        "note": "2D 框中心与真值 3D 中心投影的像素误差",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="无人机 causal 轨迹评估")
    parser.add_argument("--data-dir", default=str(C.DATA_DIR))
    parser.add_argument("--tracks", default=None,
                        help="默认 <data-dir>/results/uavTracks_causal.mat")
    parser.add_argument("--output", default=None,
                        help="默认 <data-dir>/results/evaluation.json")
    parser.add_argument("--include-tentative", action="store_true")
    parser.add_argument("--max-gap", type=float, default=0.5,
                        help="关联真值/轨迹的最大时间差（秒）")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_dir = Path(args.data_dir)
    tracks_path = Path(args.tracks) if args.tracks else (
        data_dir / "results" / "uavTracks_causal.mat"
    )
    output = Path(args.output) if args.output else (
        data_dir / "results" / "evaluation.json"
    )

    tracks = load_tracks_mat(tracks_path)
    if not args.include_tentative:
        selected = [track for track in tracks if track.get("confirmed")]
        if selected:
            tracks = selected
    truths = read_truths_csv(data_dir / "truths.csv")
    truth_index = TruthIndex(truths)

    per_track = []
    all_errors = []
    all_track_times = []
    for track in tracks:
        positions = np.asarray(track["positions"], dtype=np.float64)
        timestamps = np.asarray(track["timestamps"], dtype=np.float64)
        errors = []
        for timestamp, position in zip(timestamps, positions):
            truth = truth_index.position(float(timestamp))
            if truth is None:
                continue
            errors.append(float(np.linalg.norm(position - truth)))
        all_errors.extend(errors)
        all_track_times.extend(float(t) for t in timestamps)
        per_track.append({
            "track_id": int(track["track_id"]),
            "length": int(len(timestamps)),
            "confirmed": bool(track.get("confirmed")),
            "start": float(timestamps[0]) if timestamps.size else None,
            "end": float(timestamps[-1]) if timestamps.size else None,
            "duration": float(timestamps[-1] - timestamps[0]) if timestamps.size else 0.0,
            "error": _stats(errors),
            "ade": float(np.mean(errors)) if errors else None,
            "fde": float(errors[-1]) if errors else None,
        })

    # 真值覆盖率：每个真值时刻附近是否有轨迹样本。
    matched_truths = 0
    switch_count = 0
    last_id: Optional[int] = None
    track_times = sorted(all_track_times)
    for truth in truths:
        timestamp = float(truth["timestamp"])
        if not track_times:
            break
        index = int(np.searchsorted(track_times, timestamp))
        candidates = []
        if index < len(track_times):
            candidates.append(track_times[index])
        if index > 0:
            candidates.append(track_times[index - 1])
        if not candidates:
            continue
        nearest_time = min(candidates, key=lambda value: abs(value - timestamp))
        if abs(nearest_time - timestamp) > float(args.max_gap):
            continue
        matched_truths += 1
        # 找该时刻最近的 track id
        best_track_id = None
        best_dt = float("inf")
        for track in tracks:
            times = np.asarray(track["timestamps"], dtype=np.float64)
            if times.size == 0:
                continue
            idx = int(np.searchsorted(times, timestamp))
            local = []
            if idx < len(times):
                local.append(idx)
            if idx > 0:
                local.append(idx - 1)
            for j in local:
                dt = abs(float(times[j]) - timestamp)
                if dt < best_dt:
                    best_dt = dt
                    best_track_id = int(track["track_id"])
        if best_track_id is not None and best_dt <= float(args.max_gap):
            if last_id is not None and best_track_id != last_id:
                switch_count += 1
            last_id = best_track_id

    replay_summary = None
    replay_summary_path = data_dir / "results" / "replay" / "replay_summary.json"
    if replay_summary_path.exists():
        try:
            with replay_summary_path.open("r", encoding="utf-8") as f:
                replay_summary = json.load(f)
        except json.JSONDecodeError:
            replay_summary = None

    payload = {
        "tracks": str(tracks_path),
        "truths": str(data_dir / "truths.csv"),
        "num_tracks": len(tracks),
        "num_truths": len(truths),
        "per_track": per_track,
        "overall_error": _stats(all_errors),
        "coverage": (float(matched_truths / len(truths))
                     if truths else None),
        "id_switches": int(switch_count),
        "image_2d": _image_2d_metrics(data_dir, truth_index),
        "replay": replay_summary,
        "note": "在线指标只基于 causal 轨迹；复现误差单独在 replay_summary.json",
    }
    ensure_dir(output.parent)
    save_json(output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
