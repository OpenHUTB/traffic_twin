"""伪在线回放：把离线落盘的出口事件和到达航迹按时间戳重播。

不追求实时。目标是保证 t 时刻的处理只使用 `timestamp <= t` 的数据：

- 出口事件来自 multiObjectTracking.m 的 tracks/exitEvents.mat；
- 到达航迹来自 tracks/*_convertedCarlaTrackedData.mat（世界坐标）；
- 到达轨迹的特征只用 `t_confirm = t_first + confirm_delay` 之前的帧；
- 边界状态用 track_boundary_state(..., max_time=t_confirm)；
- OnlineJunctionLinker 的 now 只推进到当前事件时间。

用法：
    python3 -m trajectory_prediction.replay_online \
        --town baidutest2test --junctions 1 2 3 4 5

输出：
    trajectory_prediction/output/<town>/gapPredictions.mat
    trajectory_prediction/output/<town>/gapPredictions.json
    trajectory_prediction/output/<town>/matchLog.json
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # 包内导入
    from .config import PredictionConfig
    from .gap_predictor import ArrivalTrack, ExitEvent, GapPrediction, GapPredictor
    from .map_config import MapConfig, load_map
    from .mat_io import (
        load_exit_events,
        load_tracks,
        load_junction_tracks,
        save_predictions_json,
        save_predictions_mat,
        save_complete_json,
        save_complete_mat,
        track_boundary_state,
    )
    from .online_linker import MatchResult, OnlineJunctionLinker
    from .rolling_gap import RollingGapManager
except ImportError:  # 直接运行
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from trajectory_prediction.config import PredictionConfig
    from trajectory_prediction.gap_predictor import (
        ArrivalTrack,
        ExitEvent,
        GapPrediction,
        GapPredictor,
    )
    from trajectory_prediction.map_config import MapConfig, load_map
    from trajectory_prediction.mat_io import (
        load_exit_events,
        load_tracks,
        load_junction_tracks,
        save_predictions_json,
        save_predictions_mat,
        save_complete_json,
        save_complete_mat,
        track_boundary_state,
    )
    from trajectory_prediction.online_linker import (
        MatchResult,
        OnlineJunctionLinker,
    )
    from trajectory_prediction.rolling_gap import RollingGapManager

ROOT = Path(__file__).resolve().parents[1]

# 城镇配置名 -> 数据目录名
TOWN_DATA_DIR = {
    "Town10": "Town10HD_Opt",
    "Town10HD_Opt": "Town10HD_Opt",
    "Town01": "Town01",
    "HutbCarlaCity": "HutbCarlaCity",
    "baidutest2test": "baidutest2test",
}


def _assert_not_future(now: float, timestamp: float, label: str) -> None:
    if timestamp > now + 1e-9:
        raise AssertionError(
            f"{label} 时间 {timestamp:.3f} 晚于当前时刻 {now:.3f}，违反因果性"
        )


def _build_arrivals(
    tracks: Sequence[Dict],
    junction: int,
    confirm_delay: float,
) -> List[ArrivalTrack]:
    """把每条轨迹转成“确认时刻”的到达事件。

    确认时刻取首帧 + confirm_delay，只用该时刻之前的帧估计状态和特征。
    """
    arrivals: List[ArrivalTrack] = []
    for track in tracks:
        timestamps = np.asarray(track["Timestamps"], dtype=float).reshape(-1)
        if timestamps.size < 2:
            continue
        t_confirm = float(timestamps[0]) + confirm_delay
        if t_confirm > timestamps[-1]:
            continue
        mask = timestamps <= t_confirm
        if int(mask.sum()) < 2:
            continue

        try:
            state = track_boundary_state(
                track, use_last=False, max_time=t_confirm
            )
        except ValueError:
            continue

        feature: Optional[np.ndarray] = None
        features_matrix = track.get("Features")
        if features_matrix is not None:
            fm = np.asarray(features_matrix, dtype=float)
            if fm.ndim == 1:
                fm = fm.reshape(1, -1)
            if fm.shape[0] == timestamps.size:
                fm_cut = fm[mask]
                valid = ~np.all(np.isnan(fm_cut), axis=1)
                if np.any(valid):
                    raw = np.nanmedian(fm_cut[valid], axis=0)
                    # 个别维度可能全 NaN，置 0 避免余弦距离变成 NaN
                    feature = np.nan_to_num(raw, nan=0.0)

        arrivals.append(
            ArrivalTrack(
                track_id=track["TrackID"],
                junction=junction,
                state=state,
                feature=feature,
                category=track["Category"],
            )
        )
    return arrivals


def load_junction_data(
    data_dir: Path,
    town: str,
    junction: int,
    confirm_delay: float,
) -> Tuple[List[ExitEvent], List[ArrivalTrack]]:
    data_town = TOWN_DATA_DIR.get(town, town)
    tracks_dir = data_dir / data_town / f"test_data_junc{junction}" / "tracks"

    exits: List[ExitEvent] = []
    exit_path = tracks_dir / "exitEvents.mat"
    if exit_path.exists():
        exits = load_exit_events(str(exit_path))
    else:
        print(f"[警告] junc{junction} 缺少 {exit_path}")

    arrivals: List[ArrivalTrack] = []
    for filename, var_name in (
        ("vehicle_convertedCarlaTrackedData.mat", "vehicleTracks"),
        ("person_convertedCarlaTrackedData.mat", "personTracks"),
    ):
        path = tracks_dir / filename
        if not path.exists():
            continue
        tracks = load_tracks(str(path), var_name)
        arrivals.extend(
            _build_arrivals(tracks, junction, confirm_delay)
        )
    return exits, arrivals


def build_event_stream(
    mapper: MapConfig,
    exits: Sequence[ExitEvent],
    arrivals: Sequence[ArrivalTrack],
) -> List[Tuple[float, int, str, object]]:
    """按时间合并事件；同一时刻出口事件先于到达事件处理。"""
    events: List[Tuple[float, int, str, object]] = []
    for event in exits:
        corridor_ids = [
            corridor.corridor_id
            for corridor in mapper.corridors_from(event.junction)
        ]
        if not corridor_ids:
            # 拓扑终点（例如 Town10 的路口 5）没有下游走廊，无法做跨路口预测
            continue
        event.corridor_ids = corridor_ids
        events.append((event.state.timestamp, 0, "exit", event))
    for arrival in arrivals:
        events.append((arrival.state.timestamp, 1, "arrival", arrival))
    events.sort(key=lambda item: (item[0], item[1]))
    return events


def _candidate_corridors(event: ExitEvent, mapper: MapConfig):
    """返回出口事件的所有候选走廊，匹配时再按到达路口筛选。"""
    return [
        mapper.corridors[corridor_id]
        for corridor_id in event.corridor_ids
        if corridor_id in mapper.corridors
    ]


def _category_key(value: str) -> str:
    text = str(value).lower()
    if any(key in text for key in ("person", "pedestrian", "ped")):
        return "person"
    return "vehicle"


def replay(
    mapper: MapConfig,
    events: Sequence[Tuple[float, int, str, object]],
    config: PredictionConfig,
    tracks: Optional[Dict] = None,
) -> Tuple[List[GapPrediction], List[Dict], List[Dict]]:
    predictor = GapPredictor(mapper.corridors, config)
    linker = OnlineJunctionLinker(mapper.corridors, config)
    manager = RollingGapManager(predictor, config)
    tracks = tracks or {}
    match_log: List[Dict] = []

    for now, _, kind, payload in events:
        manager.step_to(now)
        if kind == "exit":
            event = payload
            _assert_not_future(now, event.state.timestamp, "出口事件")
            corridors = _candidate_corridors(event, mapper)
            if not corridors:
                continue
            exit_track = tracks.get(
                (event.junction, _category_key(event.category), event.track_id)
            )
            manager.on_exit(event, corridors, mapper, exit_track)
        else:
            arrival = payload
            _assert_not_future(now, arrival.state.timestamp, "到达事件")
            arrival_track = tracks.get(
                (
                    arrival.junction,
                    _category_key(arrival.category),
                    arrival.track_id,
                )
            )
            match = manager.match(arrival, now, linker, arrival_track)
            if match is not None:
                _assert_not_future(
                    now, match.exit_event.state.timestamp, "匹配出口"
                )
                _assert_not_future(
                    now, match.arrival.state.timestamp, "匹配到达"
                )
                match_log.append(
                    {
                        "exit_track_id": match.exit_event.track_id,
                        "exit_junction": int(match.exit_event.junction),
                        "exit_category": str(match.exit_event.category),
                        "exit_time": float(match.exit_event.state.timestamp),
                        "arrival_track_id": match.arrival.track_id,
                        "arrival_junction": int(match.arrival.junction),
                        "arrival_category": str(match.arrival.category),
                        "arrival_time": float(match.arrival.state.timestamp),
                        "corridor_id": match.corridor.corridor_id,
                        "cost": float(match.cost),
                        "road_distance": float(match.road_distance),
                        "travel_time": float(match.travel_time),
                        "mean_speed": float(match.mean_speed),
                    }
                )
        manager.expire(now)

    # 数据结束：继续推进到等待阈值之后，再清理未匹配轨迹
    if events:
        final_time = events[-1][0] + config.wait_timeout + 1.0
        manager.step_to(final_time)
        manager.expire(final_time)

    return manager.predictions(), match_log, manager.global_tracks()


def main() -> None:
    parser = argparse.ArgumentParser(description="伪在线回放跨路口预测")
    parser.add_argument("--town", default="baidutest2test")
    parser.add_argument(
        "--junctions", nargs="+", type=int, default=[1, 2, 3, 4, 5]
    )
    parser.add_argument(
        "--data-dir",
        default=str(ROOT),
        help="multi_obj_track 根目录，默认脚本上一级",
    )
    parser.add_argument(
        "--maps-root",
        default=str(Path(__file__).resolve().parent / "maps"),
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--confirm-delay",
        type=float,
        default=0.5,
        help="航迹确认延迟（秒），到达事件在首帧之后该时刻处理",
    )
    parser.add_argument(
        "--wait-timeout",
        type=float,
        default=None,
        help="预测轨迹到达检测边界后的等待阈值（秒）",
    )
    args = parser.parse_args()

    mapper = load_map(args.town, Path(args.maps_root))
    config = PredictionConfig()
    if args.wait_timeout is not None:
        config.wait_timeout = float(args.wait_timeout)

    data_dir = Path(args.data_dir)
    exits: List[ExitEvent] = []
    arrivals: List[ArrivalTrack] = []
    for junction in args.junctions:
        junction_exits, junction_arrivals = load_junction_data(
            data_dir, args.town, junction, args.confirm_delay
        )
        exits.extend(junction_exits)
        arrivals.extend(junction_arrivals)
        print(
            f"[加载] junc{junction}: 出口事件 {len(junction_exits)}, "
            f"到达航迹 {len(junction_arrivals)}"
        )

    events = build_event_stream(mapper, exits, arrivals)
    print(f"[事件流] 共 {len(events)} 个事件")

    tracks = load_junction_tracks(
        data_dir, args.town, args.junctions
    )
    predictions, match_log, complete = replay(
        mapper, events, config, tracks
    )

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path(__file__).resolve().parent / "output" / args.town
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    save_predictions_mat(str(output_dir / "gapPredictions.mat"), predictions)
    save_predictions_json(
        str(output_dir / "gapPredictions.json"), predictions
    )
    save_complete_mat(
        output_dir / "completeTrajectories.mat", complete
    )
    save_complete_json(
        output_dir / "completeTrajectories.json", complete
    )
    (output_dir / "matchLog.json").write_text(
        json.dumps(match_log, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        f"[完成] 匹配 {len(match_log)} 对, 预测 {len(predictions)} 段, "
        f"完整轨迹 {len(complete)} 条 -> {output_dir}"
    )


if __name__ == "__main__":
    main()
