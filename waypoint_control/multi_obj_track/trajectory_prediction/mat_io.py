"""与 MATLAB 现有数据格式的读写接口。

只新增读取/保存辅助函数，不修改 multi_obj_track 下的任何原有脚本。

典型链路：
    MATLAB multiObjectTracking.m
        -> tracks/trackedVehicleData.mat          （雷达坐标系）
    MATLAB convertTrackToCarlaCoordinate.m
        -> tracks/vehicle_convertedCarlaTrackedData.mat（世界坐标）
    Python 本模块 load_tracks()   ->  ExitEvent / ArrivalTrack
    Python 在线预测               ->  gapPredictions.mat / .json
    MATLAB load() / jsondecode()  ->  拼接到跨路口轨迹

注意：走廊是世界坐标，load_tracks 不做坐标转换，调用时必须传
*_convertedCarlaTrackedData.mat。
"""

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import scipy.io as sio

from .gap_predictor import BoundaryState, ExitEvent, GapPrediction

# 城镇配置名 -> 数据目录名
TOWN_DATA_DIR = {
    "Town10": "Town10HD_Opt",
    "Town10HD_Opt": "Town10HD_Opt",
    "Town01": "Town01",
    "HutbCarlaCity": "HutbCarlaCity",
    "baidutest2test": "baidutest2test",
}


def _format_track_id(value: Any) -> str:
    """统一 TrackID 字符串形式。

    MATLAB 的 exitEvents.mat 里 TrackID 可能是 double（读成 "2.0"），
    轨迹文件里可能是整数（读成 "2"）。拼接时按字符串匹配会失败，
    这里把整数值统一成 "2"。
    """
    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass
    return str(value)


def _safe_category(value: Any, default: str) -> str:
    """MATLAB string 类型经 scipy 读取后可能是 MCOS 对象，无法直接解析。

    对可解析的字符数组/字节串正常转换，否则回退到由变量名推断的默认类别。
    """
    if isinstance(value, str):
        return value
    try:
        arr = np.asarray(value)
        if arr.dtype.kind in ("U", "S"):
            text = arr.reshape(-1)[0]
            if isinstance(text, bytes):
                text = text.decode("utf-8", "ignore")
            if text:
                return str(text)
    except (TypeError, ValueError):
        pass
    return default


def load_tracks(
    mat_path: str,
    var_name: str = "vehicleTracks",
    cutoff_time: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """读取 MATLAB 保存的轨迹结构（vehicleTracks / personTracks）。

    返回 list[dict]，字段与 replay_trajectory.py 的 load_tracks 对齐：
        TrackID, Positions(N,3), Timestamps(N,), Features(可选), Category

    若给出 cutoff_time，只保留 timestamps <= cutoff_time 的帧，并用这些帧
    重算特征中位数。这是严格因果回放的必要条件：不能使用轨迹在
    cutoff_time 之后的观测。
    """
    path = Path(mat_path)
    if not path.exists():
        raise FileNotFoundError(f"轨迹文件不存在: {path}")

    default_category = "person" if "person" in var_name.lower() else "vehicle"

    data = sio.loadmat(
        str(path), squeeze_me=True, struct_as_record=False
    )
    if var_name in data:
        raw = data[var_name]
    else:
        candidates = [k for k in data if not k.startswith("__")]
        if not candidates:
            raise KeyError(f"{path} 中没有可用的轨迹变量")
        raw = data[candidates[0]]

    tracks: List[Dict[str, Any]] = []
    for item in np.atleast_1d(raw).flat:
        positions = np.asarray(getattr(item, "Positions", []), dtype=float)
        timestamps = np.asarray(
            getattr(item, "Timestamps", []), dtype=float
        ).reshape(-1)
        if positions.ndim != 2 or positions.shape[0] != timestamps.size:
            continue
        if positions.shape[0] < 2:
            continue

        # 逐帧特征矩阵，用于按时间截断后重算中位数
        features_matrix = getattr(item, "Features", None)
        fm: Optional[np.ndarray]
        if features_matrix is None or np.size(features_matrix) == 0:
            fm = None
        else:
            fm = np.asarray(features_matrix, dtype=float)
            if fm.ndim == 1:
                fm = fm.reshape(1, -1)
            if fm.shape[0] != timestamps.size and fm.shape[1] == timestamps.size:
                fm = fm.T
            if fm.shape[0] != timestamps.size:
                fm = None

        if cutoff_time is not None:
            mask = timestamps <= cutoff_time
            if not np.any(mask):
                continue
            positions = positions[mask]
            timestamps = timestamps[mask]
            if fm is not None:
                fm_cut = fm[mask]
                valid = ~np.all(np.isnan(fm_cut), axis=1)
                feature_arr = (
                    np.nanmedian(fm_cut[valid], axis=0)
                    if np.any(valid)
                    else None
                )
            else:
                feature_arr = None
        else:
            feature = getattr(item, "RepresentativeFeature", None)
            if feature is not None and np.size(feature) > 0:
                feature_arr = np.asarray(feature, dtype=float).reshape(-1)
            elif fm is not None:
                valid = ~np.all(np.isnan(fm), axis=1)
                feature_arr = (
                    np.nanmedian(fm[valid], axis=0)
                    if np.any(valid)
                    else None
                )
            else:
                feature_arr = None

        tracks.append(
            {
                "TrackID": _format_track_id(getattr(item, "TrackID", "")),
                "Positions": positions,
                "Timestamps": timestamps,
                "Feature": feature_arr,
                "Features": fm,   # 逐帧特征矩阵，供回放按 cutoff_time 重算中位数
                "Category": _safe_category(
                    getattr(item, "Categories", default_category),
                    default_category,
                ),
            }
        )
    return tracks


def track_boundary_state(
    track: Dict[str, Any],
    use_last: bool = True,
    max_time: Optional[float] = None,
) -> BoundaryState:
    """从一条轨迹取首/末时刻的边界状态。

    速度和加速度用末（首）若干点的中心差分估计，比单帧滤波状态稳。
    若给出 max_time，只使用 timestamps <= max_time 的帧，保证因果。
    """
    positions = np.asarray(track["Positions"], dtype=float)
    timestamps = np.asarray(track["Timestamps"], dtype=float).reshape(-1)

    if max_time is not None:
        mask = timestamps <= max_time
        if not np.any(mask):
            raise ValueError("max_time 早于轨迹起点，无法估计边界状态")
        positions = positions[mask]
        timestamps = timestamps[mask]

    n = positions.shape[0]
    if n < 2:
        return BoundaryState(
            timestamp=float(timestamps[-1]),
            position=positions[-1],
            velocity=np.zeros(3),
            acceleration=np.zeros(3),
        )
    k = min(n, 5)

    if use_last:
        t = timestamps[-1]
        p = positions[-1]
        seg_t = timestamps[-k:]
        seg_p = positions[-k:]
    else:
        t = timestamps[0]
        p = positions[0]
        seg_t = timestamps[:k]
        seg_p = positions[:k]

    order = np.argsort(seg_t)
    seg_t = seg_t[order]
    seg_p = seg_p[order]

    velocity = np.zeros(3, dtype=float)
    acceleration = np.zeros(3, dtype=float)
    if seg_t.size >= 2 and seg_t[-1] > seg_t[0]:
        velocity = (seg_p[-1] - seg_p[0]) / (seg_t[-1] - seg_t[0])
    if seg_t.size >= 3:
        # 二次最小二乘估计加速度：p = p0 + v*t + 0.5*a*t^2
        dt = seg_t - t
        design = np.stack([np.ones_like(dt), dt, 0.5 * dt * dt], axis=1)
        coeffs, *_ = np.linalg.lstsq(design, seg_p, rcond=None)
        acceleration = coeffs[2]

    return BoundaryState(
        timestamp=float(t),
        position=p,
        velocity=velocity,
        acceleration=acceleration,
    )


def load_exit_events(mat_path: str) -> List[ExitEvent]:
    """读取 multiObjectTracking.m 保存的出口事件。

    文件为 tracks/exitEvents.mat，包含 vehicleExitEvents 和
    personExitEvents。位置/速度/加速度已是 CARLA 世界坐标，
    可直接与走廊投影。
    """
    path = Path(mat_path)
    if not path.exists():
        raise FileNotFoundError(f"出口事件文件不存在: {path}")

    data = sio.loadmat(
        str(path), squeeze_me=True, struct_as_record=False
    )
    events: List[ExitEvent] = []
    for var_name in ("vehicleExitEvents", "personExitEvents"):
        raw = data.get(var_name)
        if raw is None:
            continue
        default_cat = "person" if "person" in var_name.lower() else "vehicle"
        for item in np.atleast_1d(raw).flat:
            feature = getattr(item, "Feature", None)
            if feature is None or np.size(feature) == 0:
                feature_arr = None
            else:
                feature_arr = np.asarray(feature, dtype=float).reshape(-1)

            events.append(
                ExitEvent(
                    track_id=_format_track_id(getattr(item, "TrackID", "")),
                    junction=int(getattr(item, "Junction", 0)),
                    state=BoundaryState(
                        timestamp=float(getattr(item, "ExitTime", 0.0)),
                        position=np.asarray(
                            getattr(item, "Position", [0, 0, 0]),
                            dtype=float,
                        ).reshape(3),
                        velocity=np.asarray(
                            getattr(item, "Velocity", [0, 0, 0]),
                            dtype=float,
                        ).reshape(3),
                        acceleration=np.asarray(
                            getattr(item, "Acceleration", [0, 0, 0]),
                            dtype=float,
                        ).reshape(3),
                    ),
                    feature=feature_arr,
                    category=_safe_category(
                        getattr(item, "Category", default_cat),
                        default_cat,
                    ),
                )
            )
    return events


def save_predictions_json(
    path: str, predictions: Sequence[GapPrediction]
) -> None:
    """保存为 JSON，MATLAB 端可用 jsondecode 读取。"""
    payload = [
        {
            "track_id": str(p.track_id),
            "category": str(p.category),
            "corridor_id": str(p.corridor_id),
            "stage": int(p.stage),
            "t_start": float(p.t_start),
            "t_end": float(p.t_end),
            "times": np.asarray(p.times, dtype=float).tolist(),
            "positions": np.asarray(p.positions, dtype=float).tolist(),
            "velocities": np.asarray(p.velocities, dtype=float).tolist(),
        }
        for p in predictions
    ]
    Path(path).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def save_predictions_mat(
    path: str,
    predictions: Sequence[GapPrediction],
    var_name: str = "gapPredictions",
) -> None:
    """保存为 MATLAB 可读的 .mat。

    MATLAB 端读出来是 1xN cell，每个元素是 struct；
    遍历方式见 README 的“与 MATLAB 对接”一节。
    """
    arr = np.empty((1, len(predictions)), dtype=object)
    for i, p in enumerate(predictions):
        arr[0, i] = {
            "track_id": str(p.track_id),
            "Category": str(p.category),
            "corridor_id": str(p.corridor_id),
            "stage": float(p.stage),
            "t_start": float(p.t_start),
            "t_end": float(p.t_end),
            "times": np.asarray(p.times, dtype=float).reshape(1, -1),
            "positions": np.asarray(p.positions, dtype=float),
            "velocities": np.asarray(p.velocities, dtype=float),
        }
    sio.savemat(str(path), {var_name: arr}, do_compression=True)


def load_junction_tracks(
    data_dir: Path, town: str, junctions: Sequence[int]
) -> Dict[Tuple[int, str, str], Dict]:
    """加载每个路口的世界坐标轨迹，key = (junction, category, TrackID)。

    车辆和行人的 TrackID 可能重复（都从 1 开始），只用 TrackID 做索引
    会让行人轨迹覆盖车辆轨迹，拼接时取错 A/B 段。
    """
    data_town = TOWN_DATA_DIR.get(town, town)
    tracks: Dict[Tuple[int, str, str], Dict] = {}
    for junction in junctions:
        junction_dir = (
            data_dir / data_town / f"test_data_junc{junction}" / "tracks"
        )
        for filename, var_name in (
            ("vehicle_convertedCarlaTrackedData.mat", "vehicleTracks"),
            ("person_convertedCarlaTrackedData.mat", "personTracks"),
        ):
            path = junction_dir / filename
            if not path.exists():
                continue
            category = "person" if "person" in var_name.lower() else "vehicle"
            for track in load_tracks(str(path), var_name):
                tracks[(junction, category, track["TrackID"])] = track
    return tracks


def save_complete_json(path: Path, trajectories: Sequence[Dict]) -> None:
    payload = []
    for traj in trajectories:
        payload.append(
            {
                "GlobalID": traj["GlobalID"],
                "ExitJunction": int(traj["ExitJunction"]),
                "ArrivalJunction": int(traj["ArrivalJunction"]),
                "ExitTrackID": traj["ExitTrackID"],
                "ArrivalTrackID": traj["ArrivalTrackID"],
                "Category": str(traj.get("Category", "vehicle")),
                "Stage": int(traj["Stage"]),
                "Closed": bool(traj["Closed"]),
                "JoinGapStart": float(traj["JoinGapStart"]),
                "JoinGapEnd": float(traj["JoinGapEnd"]),
                "GapIntervals": [
                    [float(a), float(b)]
                    for a, b in traj.get("GapIntervals", [])
                ],
                "Times": traj["Times"].tolist(),
                "Positions": traj["Positions"].tolist(),
                "Velocities": traj["Velocities"].tolist(),
            }
        )
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def save_complete_mat(path: Path, trajectories: Sequence[Dict]) -> None:
    arr = np.empty((1, len(trajectories)), dtype=object)
    for i, traj in enumerate(trajectories):
        arr[0, i] = {
            "GlobalID": traj["GlobalID"],
            "ExitJunction": float(traj["ExitJunction"]),
            "ArrivalJunction": float(traj["ArrivalJunction"]),
            "ExitTrackID": traj["ExitTrackID"],
            "ArrivalTrackID": traj["ArrivalTrackID"],
            "Category": str(traj.get("Category", "vehicle")),
            "Stage": float(traj["Stage"]),
            "Closed": float(traj["Closed"]),
            "JoinGapStart": float(traj["JoinGapStart"]),
            "JoinGapEnd": float(traj["JoinGapEnd"]),
            "GapIntervals": np.asarray(
                traj.get("GapIntervals", []), dtype=float
            ).reshape(-1, 2),
            "Times": np.asarray(traj["Times"], dtype=float).reshape(1, -1),
            "Positions": np.asarray(traj["Positions"], dtype=float),
            "Velocities": np.asarray(traj["Velocities"], dtype=float),
        }
    sio.savemat(
        str(path), {"completeTrajectories": arr}, do_compression=True
    )
