"""将完整跨路口轨迹与真值对比，计算 ADE、FDE 和匹配率。

真值位于每个路口的 vehicle_data/truths.mat 与 pedestrian_data/truths.mat，
坐标为雷达坐标系，这里按路口外参转到 CARLA 世界坐标。

评价方式：
- 对完整轨迹的每个时间点，在真值中找时间差不超过 max_dt 的最近目标；
- 最近距离不超过 max_distance 时视为匹配；
- ADE 为所有匹配点的平均距离；
- FDE 为每条轨迹最后一个匹配点的距离平均值；
- 匹配率为匹配点数除以总轨迹点数。

用法：
    python3 -m trajectory_prediction.evaluate_complete \
        --town Town10 --junctions 1 2 3 4 5
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import scipy.io as sio
from scipy.optimize import linear_sum_assignment

try:  # 包内导入
    from .config import JUNCTION_CENTERS
    from .mat_io import TOWN_DATA_DIR
except ImportError:  # 直接运行
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from trajectory_prediction.config import JUNCTION_CENTERS
    from trajectory_prediction.mat_io import TOWN_DATA_DIR

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class TruthTrack:
    junction: int
    category: str
    truth_id: int
    times: np.ndarray
    positions: np.ndarray


def _radar_to_world(
    position: np.ndarray, junction: int, town: str
) -> np.ndarray:
    """雷达坐标 -> 世界坐标，只用 xy。

    TransformationMatrix 的旋转约为 [0, -1; 1, 0]，
    平移量就是该路口的世界坐标中心。
    """
    cx, cy = JUNCTION_CENTERS[town][junction]
    pos = np.asarray(position, dtype=float).reshape(-1)
    return np.array([-pos[1] + cx, pos[0] + cy])


def load_truth_tracks(
    data_dir: Path, town: str, junctions: Sequence[int]
) -> List[TruthTrack]:
    """优先加载覆盖全图的 ground_truth，回退到路口级 truths.mat。"""
    data_town = TOWN_DATA_DIR.get(town, town)
    tracks: List[TruthTrack] = []
    complete_loaded = False

    for filename, key, id_field, category in (
        ("vehicle_ground_truth.mat", "vehicle_cells", "vehicleID", "vehicle"),
        (
            "pedestrian_ground_truth.mat",
            "pedestrian_cells",
            "pedestrianID",
            "person",
        ),
    ):
        path = data_dir / data_town / filename
        if not path.exists():
            continue
        data = sio.loadmat(
            str(path), squeeze_me=True, struct_as_record=False
        )
        cells = data.get(key)
        if cells is None:
            continue
        complete_loaded = True
        for cell in np.atleast_1d(cells).flat:
            positions = np.asarray(
                getattr(cell, "wrl_pos", []), dtype=float
            )
            if positions.ndim != 2 or positions.shape[0] < 2:
                continue
            times = np.arange(positions.shape[0], dtype=float) * 0.05
            valid = np.all(np.isfinite(positions), axis=1)
            valid &= np.linalg.norm(positions[:, :2], axis=1) > 1e-3
            if int(valid.sum()) < 2:
                continue
            tracks.append(
                TruthTrack(
                    junction=-1,
                    category=category,
                    truth_id=int(getattr(cell, id_field, -1)),
                    times=times[valid],
                    positions=positions[valid, :2],
                )
            )
    if complete_loaded:
        return tracks

    # 回退：路口级 truths.mat，雷达坐标转世界坐标
    for junction in junctions:
        for folder, category in (
            ("vehicle_data", "vehicle"),
            ("pedestrian_data", "person"),
        ):
            path = (
                data_dir
                / data_town
                / f"test_data_junc{junction}"
                / folder
                / "truths.mat"
            )
            if not path.exists():
                continue
            data = sio.loadmat(
                str(path), squeeze_me=True, struct_as_record=False
            )
            raw = data.get("truths")
            if raw is None:
                continue
            groups: Dict[int, List] = {}
            for item in np.atleast_1d(raw).flat:
                truth_id = int(getattr(item, "TruthID", -1))
                timestamp = float(getattr(item, "Time", 0.0))
                position = _radar_to_world(
                    getattr(item, "Position", [0, 0, 0]),
                    junction,
                    town,
                )
                groups.setdefault(truth_id, []).append(
                    (timestamp, position)
                )
            for truth_id, items in groups.items():
                items.sort(key=lambda value: value[0])
                tracks.append(
                    TruthTrack(
                        junction=junction,
                        category=category,
                        truth_id=truth_id,
                        times=np.array([value[0] for value in items]),
                        positions=np.array([value[1] for value in items]),
                    )
                )
    return tracks


def _nearest_distance(
    timestamp: float,
    position: np.ndarray,
    truth_tracks: Sequence[TruthTrack],
    max_dt: float,
) -> Optional[float]:
    best: Optional[float] = None
    for track in truth_tracks:
        index = int(np.searchsorted(track.times, timestamp))
        for candidate in (index - 1, index):
            if 0 <= candidate < track.times.size:
                if abs(track.times[candidate] - timestamp) <= max_dt:
                    dist = float(
                        np.linalg.norm(
                            track.positions[candidate] - position[:2]
                        )
                    )
                    if best is None or dist < best:
                        best = dist
    return best


def _cat_entry() -> Dict:
    return {
        "distances": [],
        "all_distances": [],
        "fde": [],
        "track_ade": [],
        "track_fde": [],
        "track_coverage": [],
        "total": 0,
        "matched": 0,
    }


def _new_entry() -> Dict:
    return {
        "distances": [],
        "all_distances": [],
        "fde": [],
        "track_ade": [],
        "track_fde": [],
        "track_coverage": [],
        "total": 0,
        "matched": 0,
        "by_category": {},
    }


def _quantiles(values: Sequence[float]) -> Dict:
    if not values:
        return {"P50": None, "P90": None, "P95": None}
    array = np.asarray(values, dtype=float)
    return {
        "P50": float(np.percentile(array, 50)),
        "P90": float(np.percentile(array, 90)),
        "P95": float(np.percentile(array, 95)),
    }


def _track_summary(entry: Dict) -> Dict:
    coverage = entry["track_coverage"]
    if not coverage:
        return {
            "Track-ADE": None,
            "Track-FDE": None,
            "Track-Coverage": None,
            "Track-MatchRate": None,
        }
    return {
        "Track-ADE": float(np.mean(entry["track_ade"])),
        "Track-FDE": float(np.mean(entry["track_fde"])),
        "Track-Coverage": float(np.mean(coverage)),
        "Track-MatchRate": float(
            np.mean([1.0 if value >= 0.8 else 0.0 for value in coverage])
        ),
    }


def _summarize(entry: Dict) -> Dict:
    by_category = {}
    for category, cat_entry in entry["by_category"].items():
        cat_summary = {
            "ADE": (
                float(np.mean(cat_entry["distances"]))
                if cat_entry["distances"]
                else None
            ),
            "FDE": (
                float(np.mean(cat_entry["fde"]))
                if cat_entry["fde"]
                else None
            ),
            "matched_points": cat_entry["matched"],
            "total_points": cat_entry["total"],
            "match_rate": cat_entry["matched"] / max(cat_entry["total"], 1),
        }
        cat_summary.update(_quantiles(cat_entry["all_distances"]))
        cat_summary.update(_track_summary(cat_entry))
        by_category[category] = cat_summary

    summary = {
        "ADE": (
            float(np.mean(entry["distances"]))
            if entry["distances"]
            else None
        ),
        "FDE": (
            float(np.mean(entry["fde"])) if entry["fde"] else None
        ),
        "matched_points": entry["matched"],
        "total_points": entry["total"],
        "match_rate": entry["matched"] / max(entry["total"], 1),
        "by_category": by_category,
    }
    summary.update(_quantiles(entry["all_distances"]))
    summary.update(_track_summary(entry))
    return summary


def evaluate(
    complete: Sequence[Dict],
    truth_tracks: Sequence[TruthTrack],
    max_dt: float = 0.1,
    vehicle_distance: float = 3.0,
    person_distance: float = 2.0,
) -> Dict:
    zones = {
        "overall": _new_entry(),
        "intersection": _new_entry(),
        "unknown": _new_entry(),
    }
    track_meta = {}
    track_zone_total = {}
    pred_by_time = {}

    for track_idx, track in enumerate(complete):
        category = str(track.get("Category", "vehicle"))
        times = np.asarray(track["Times"], dtype=float)
        positions = np.asarray(track["Positions"], dtype=float)
        gaps = track.get("GapIntervals", [])
        track_meta[track_idx] = {"category": category}
        track_zone_total[track_idx] = {
            "overall": 0,
            "intersection": 0,
            "unknown": 0,
        }
        for timestamp, position in zip(times, positions):
            in_gap = any(
                float(start) <= timestamp <= float(end)
                for start, end in gaps
            )
            key = round(float(timestamp), 2)
            pred_by_time.setdefault(key, []).append(
                {
                    "track_idx": track_idx,
                    "category": category,
                    "position": position,
                    "in_gap": in_gap,
                }
            )
            zone_names = ["overall"] + (
                ["unknown"] if in_gap else ["intersection"]
            )
            for zone_name in zone_names:
                track_zone_total[track_idx][zone_name] += 1

    truth_by_time = {}
    for track in truth_tracks:
        for timestamp, position in zip(track.times, track.positions):
            key = round(float(timestamp), 2)
            truth_by_time.setdefault(key, []).append(
                {
                    "category": track.category,
                    "position": position,
                }
            )

    # 逐帧、按类别做一对一匈牙利匹配
    matches = []
    for timestamp, predictions in pred_by_time.items():
        truths = truth_by_time.get(timestamp, [])
        for category in ("vehicle", "person"):
            preds = [
                item
                for item in predictions
                if item["category"] == category
            ]
            candidates = [
                item
                for item in truths
                if item["category"] == category
            ]
            if not preds or not candidates:
                continue
            threshold = (
                person_distance
                if category == "person"
                else vehicle_distance
            )
            pred_xy = np.asarray(
                [item["position"][:2] for item in preds]
            )
            truth_xy = np.asarray(
                [item["position"] for item in candidates]
            )
            distances = np.linalg.norm(
                pred_xy[:, None, :] - truth_xy[None, :, :], axis=2
            )
            distances = np.nan_to_num(
                distances, nan=1e6, posinf=1e6, neginf=1e6
            )
            cost = distances.copy()
            cost[distances > threshold] = 1e6
            rows, cols = linear_sum_assignment(cost)
            for row, col in zip(rows, cols):
                if distances[row, col] <= threshold:
                    matches.append(
                        (
                            float(timestamp),
                            int(preds[row]["track_idx"]),
                            bool(preds[row]["in_gap"]),
                            float(distances[row, col]),
                        )
                    )

    matches.sort(key=lambda item: (item[1], item[0]))

    for track_idx, totals in track_zone_total.items():
        category = track_meta[track_idx]["category"]
        for zone_name, count in totals.items():
            entry = zones[zone_name]
            entry["total"] += count
            cat_entry = entry["by_category"].setdefault(
                category, _cat_entry()
            )
            cat_entry["total"] += count

    matched_by_track = {}
    for _, track_idx, in_gap, distance in matches:
        category = track_meta[track_idx]["category"]
        zone_names = ["overall"] + (
            ["unknown"] if in_gap else ["intersection"]
        )
        for zone_name in zone_names:
            entry = zones[zone_name]
            entry["distances"].append(distance)
            entry["all_distances"].append(distance)
            entry["matched"] += 1
            cat_entry = entry["by_category"].setdefault(
                category, _cat_entry()
            )
            cat_entry["distances"].append(distance)
            cat_entry["all_distances"].append(distance)
            cat_entry["matched"] += 1
            matched_by_track.setdefault(track_idx, {}).setdefault(
                zone_name, []
            ).append(distance)

    for track_idx, zones_matched in matched_by_track.items():
        category = track_meta[track_idx]["category"]
        for zone_name, values in zones_matched.items():
            coverage = len(values) / max(
                track_zone_total[track_idx][zone_name], 1
            )
            track_ade = float(np.mean(values))
            track_fde = values[-1]
            entry = zones[zone_name]
            entry["fde"].append(track_fde)
            entry["track_ade"].append(track_ade)
            entry["track_fde"].append(track_fde)
            entry["track_coverage"].append(coverage)
            cat_entry = entry["by_category"].setdefault(
                category, _cat_entry()
            )
            cat_entry["fde"].append(track_fde)
            cat_entry["track_ade"].append(track_ade)
            cat_entry["track_fde"].append(track_fde)
            cat_entry["track_coverage"].append(coverage)

    return {
        "num_tracks": len(complete),
        "overall": _summarize(zones["overall"]),
        "intersection": _summarize(zones["intersection"]),
        "unknown": _summarize(zones["unknown"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="完整轨迹与真值对比")
    parser.add_argument("--town", default="Town10")
    parser.add_argument(
        "--complete",
        default=None,
        help="completeTrajectories.json 路径",
    )
    parser.add_argument("--data-dir", default=str(ROOT))
    parser.add_argument(
        "--junctions", nargs="+", type=int, default=[1, 2, 3, 4, 5]
    )
    parser.add_argument("--vehicle-distance", type=float, default=3.0)
    parser.add_argument("--person-distance", type=float, default=2.0)
    parser.add_argument("--max-dt", type=float, default=0.1)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    complete_path = (
        Path(args.complete)
        if args.complete
        else Path(__file__).resolve().parent
        / "output"
        / args.town
        / "completeTrajectories.json"
    )
    if not complete_path.exists():
        raise FileNotFoundError(f"完整轨迹文件不存在: {complete_path}")

    complete = json.loads(complete_path.read_text(encoding="utf-8"))
    if complete and not any(track.get("GapIntervals") for track in complete):
        print(
            "[警告] completeTrajectories 缺少 GapIntervals，未知区域点会被计入路口内；"
            "请重新运行 replay_online 生成带 GapIntervals 的完整轨迹。"
        )
    truth_tracks = load_truth_tracks(
        Path(args.data_dir), args.town, args.junctions
    )
    summary = evaluate(
        complete,
        truth_tracks,
        max_dt=args.max_dt,
        vehicle_distance=args.vehicle_distance,
        person_distance=args.person_distance,
    )

    output_path = (
        Path(args.output)
        if args.output
        else complete_path.parent / "evaluation.json"
    )
    output_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"完整轨迹: {summary['num_tracks']} 条")
    for zone_name, label in (
        ("overall", "整体"),
        ("intersection", "路口内"),
        ("unknown", "未知区域"),
    ):
        data = summary[zone_name]
        ade = "nan" if data["ADE"] is None else f"{data['ADE']:.2f}"
        fde = "nan" if data["FDE"] is None else f"{data['FDE']:.2f}"
        track_ade = (
            "nan"
            if data["Track-ADE"] is None
            else f"{data['Track-ADE']:.2f}"
        )
        track_cov = (
            "nan"
            if data["Track-Coverage"] is None
            else f"{data['Track-Coverage']:.1%}"
        )
        print(
            f"{label}: ADE {ade} m, FDE {fde} m, "
            f"匹配率 {data['match_rate']:.1%}, "
            f"Track-ADE {track_ade} m, 覆盖率 {track_cov}"
        )
        for category, cat_data in data["by_category"].items():
            cat_ade = (
                "nan"
                if cat_data["ADE"] is None
                else f"{cat_data['ADE']:.2f}"
            )
            cat_fde = (
                "nan"
                if cat_data["FDE"] is None
                else f"{cat_data['FDE']:.2f}"
            )
            print(
                f"  {category}: ADE {cat_ade} m, FDE {cat_fde} m, "
                f"匹配率 {cat_data['match_rate']:.1%}"
            )
    print(f"结果已保存到 {output_path}")


if __name__ == "__main__":
    main()
