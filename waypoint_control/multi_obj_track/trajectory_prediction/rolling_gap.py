"""逐帧滚动的未知区域预测。

与《Trajectory Prediction in Unknown Areas》一节一致：

- 目标离开 A 后，每一帧以当前预测状态为起点、下一路口的检测边界
  为终点解一次五次多项式，只取下一帧输出；
- 预测位置到达检测边界后停止前进，进入等待；
- 等待超过 wait_timeout 仍未匹配，删除该预测轨迹；
- 若在到达边界前匹配成功，立即以 B 的到达位置为终点重解当前帧。

不再使用固定的最大预测时长。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import PredictionConfig, speed_bounds
from .corridor import Corridor
from .gap_predictor import (
    ArrivalTrack,
    BoundaryState,
    ExitEvent,
    GapPrediction,
    GapPredictor,
)
from .online_linker import MatchResult, OnlineJunctionLinker


@dataclass
class BlindState:
    """目标处于盲区时对外输出的冻结状态与不确定区域。"""

    track_id: str
    junction: int
    category: str
    corridor_id: str
    timestamp: float
    last_position: np.ndarray
    last_velocity: np.ndarray
    last_acceleration: np.ndarray
    s_min: float
    s_max: float
    l_max: float


@dataclass
class GapTrack:
    track_id: str
    junction: int
    category: str
    corridor: Corridor
    exit_event: ExitEvent
    entry_s: float
    height: float
    t: float
    s: float
    l: float
    vs: float
    vl: float
    as_: float
    al: float
    exit_track: Optional[Dict] = None
    status: str = "predicting"   # predicting / waiting / matched / lost
    wait_start: Optional[float] = None
    times: List[float] = field(default_factory=list)
    positions: List[np.ndarray] = field(default_factory=list)
    velocities: List[np.ndarray] = field(default_factory=list)


@dataclass
class CompleteTrack:
    """匹配成功后的完整跨路口轨迹，B 段随时间继续追加。"""

    global_id: str
    exit_track_id: str
    arrival_track_id: str
    exit_junction: int
    arrival_junction: int
    stage: int
    category: str
    closed: bool
    times: List[float]
    positions: List[np.ndarray]
    join_gap_start: float
    join_gap_end: float
    gap_intervals: List[Tuple[float, float]]
    arrival_track: Optional[Dict] = None
    b_next_index: int = 0


class RollingGapManager:
    """管理所有逐帧预测的未知区域轨迹。"""

    def __init__(
        self,
        predictor: GapPredictor,
        config: PredictionConfig,
    ) -> None:
        self.predictor = predictor
        self.config = config
        self.tracks: List[GapTrack] = []
        self.completed_tracks: List[CompleteTrack] = []

    def on_exit(
        self,
        event: ExitEvent,
        corridors: List[Corridor],
        mapper,
        exit_track: Optional[Dict] = None,
    ) -> List[GapTrack]:
        """为每条候选走廊各建一条预测轨迹，匹配时再按到达路口筛选。"""
        created: List[GapTrack] = []
        for corridor in corridors:
            entry_range = mapper.effective_range(
                corridor.to_junction, event.category
            )
            entry_s = max(0.0, corridor.length - entry_range)

            s, l = corridor.project(event.state.position)
            _, tangent, normal = corridor.pose_at(s)
            pos_on_corridor, _, _ = corridor.pose_at(s)
            vel = np.asarray(event.state.velocity[:2], dtype=float)
            acc = np.asarray(event.state.acceleration[:2], dtype=float)

            track = GapTrack(
                track_id=f"{event.track_id}@{corridor.corridor_id}",
                junction=event.junction,
                category=event.category,
                corridor=corridor,
                exit_event=event,
                entry_s=float(entry_s),
                height=float(event.state.position[2] - pos_on_corridor[2]),
                t=float(event.state.timestamp),
                s=float(s),
                l=float(l),
                vs=float(vel @ tangent),
                vl=float(vel @ normal),
                as_=float(acc @ tangent),
                al=float(acc @ normal),
                exit_track=exit_track,
            )
            track.times.append(track.t)
            track.positions.append(
                np.asarray(event.state.position, dtype=float)
            )
            track.velocities.append(
                np.asarray(event.state.velocity, dtype=float)
            )

            if track.s >= track.entry_s - 1e-6:
                track.status = "waiting"
                track.wait_start = track.t
            self.tracks.append(track)
            created.append(track)
        return created

    def step_to(self, now: float) -> None:
        """把所有 predicting 轨迹推进到当前时刻。"""
        dt_nominal = self.config.rolling_dt
        for track in self.tracks:
            if track.status != "predicting":
                continue
            while track.t < now - 1e-9:
                if track.s >= track.entry_s - 1e-6:
                    track.status = "waiting"
                    track.wait_start = track.t
                    break
                dt = min(dt_nominal, now - track.t)
                s, l, vs, vl, as_, al = self.predictor.predict_step(
                    track.corridor,
                    track.s,
                    track.l,
                    track.vs,
                    track.vl,
                    track.as_,
                    track.al,
                    track.entry_s,
                )
                track.t += dt
                track.s, track.l = s, l
                track.vs, track.vl = vs, vl
                track.as_, track.al = as_, al

                world = track.corridor.sample_positions(s, l)
                world[2] += track.height
                _, tangent, normal = track.corridor.pose_at(s)
                velocity = np.array(
                    [
                        vs * tangent[0] + vl * normal[0],
                        vs * tangent[1] + vl * normal[1],
                        0.0,
                    ]
                )
                track.times.append(track.t)
                track.positions.append(world)
                track.velocities.append(velocity)

                if track.s >= track.entry_s - 1e-6:
                    track.status = "waiting"
                    track.wait_start = track.t
                    break

        for complete in self.completed_tracks:
            self._append_b(complete, now)

    def match(
        self,
        arrival: ArrivalTrack,
        now: float,
        linker: OnlineJunctionLinker,
        arrival_track: Optional[Dict] = None,
    ) -> Optional[MatchResult]:
        best: Optional[MatchResult] = None
        best_track: Optional[GapTrack] = None
        for track in self.tracks:
            if track.status not in ("predicting", "waiting"):
                continue
            if track.corridor.to_junction != arrival.junction:
                continue
            result = linker._score(
                track.exit_event, arrival, track.corridor, now
            )
            if result is None:
                continue
            if best is None or result.cost < best.cost:
                best = result
                best_track = track
        if best is None or best_track is None:
            return None
        self._finish(best_track, arrival, now, arrival_track)
        return best

    def _finish(
        self,
        track: GapTrack,
        arrival: ArrivalTrack,
        now: float,
        arrival_track: Optional[Dict],
    ) -> None:
        corr = track.corridor
        pos_on_corridor, _, _ = corr.pose_at(track.s)
        f0 = {
            "s": track.s,
            "l": track.l,
            "vs": track.vs,
            "vl": track.vl,
            "as": track.as_,
            "al": track.al,
            "z": pos_on_corridor[2] + track.height,
            "ground_z": pos_on_corridor[2],
        }
        f1 = self.predictor._frenet(corr, arrival.state)
        T = max(
            arrival.state.timestamp - track.t, self.config.rolling_dt
        )
        pred = self.predictor._fit(
            corr=corr,
            f0=f0,
            f1=f1,
            t0=track.t,
            t1=track.t + T,
            stage=2,
            track_id=track.track_id,
        )
        track.times.extend(pred.times[1:].tolist())
        track.positions.extend(pred.positions[1:])
        track.velocities.extend(pred.velocities[1:])
        track.status = "matched"

        # A 段 + gap 段
        a_times = np.asarray(
            track.exit_track["Timestamps"] if track.exit_track else [],
            dtype=float,
        )
        a_positions = np.asarray(
            track.exit_track["Positions"] if track.exit_track else [],
            dtype=float,
        )
        if a_times.size:
            a_mask = a_times <= track.times[0]
            a_times = a_times[a_mask]
            a_positions = a_positions[a_mask]

        times = list(a_times) + list(track.times)
        positions = list(a_positions) + list(track.positions)
        order = np.argsort(np.asarray(times))
        times = [times[i] for i in order]
        positions = [positions[i] for i in order]

        # B 段从到达时刻开始，随 B 路口跟踪逐帧追加
        b_times = np.asarray(
            arrival_track["Timestamps"] if arrival_track else [],
            dtype=float,
        )
        b_positions = np.asarray(
            arrival_track["Positions"] if arrival_track else [],
            dtype=float,
        )
        b_idx = int(
            np.searchsorted(b_times, arrival.state.timestamp, side="left")
        )

        a_last = (
            a_positions[-1]
            if a_positions.size
            else np.asarray(track.positions[0])
        )
        join_start = float(
            np.linalg.norm(a_last - np.asarray(track.positions[0]))
        )
        join_end = (
            float(
                np.linalg.norm(
                    np.asarray(track.positions[-1]) - b_positions[b_idx]
                )
            )
            if b_idx < b_positions.shape[0]
            else float("nan")
        )

        complete = CompleteTrack(
            global_id=(
                f"j{track.junction}-{track.exit_event.track_id}"
                f"_j{arrival.junction}-{arrival.track_id}"
            ),
            exit_track_id=track.exit_event.track_id,
            arrival_track_id=arrival.track_id,
            exit_junction=track.junction,
            arrival_junction=arrival.junction,
            stage=2,
            category=track.category,
            closed=True,
            times=times,
            positions=positions,
            join_gap_start=join_start,
            join_gap_end=join_end,
            gap_intervals=[(track.times[0], track.times[-1])],
            arrival_track=arrival_track,
            b_next_index=b_idx,
        )
        self._append_b(complete, now)
        self.completed_tracks.append(complete)

    def _append_b(self, complete: CompleteTrack, now: float) -> None:
        track = complete.arrival_track
        if track is None:
            return
        times = np.asarray(track["Timestamps"], dtype=float)
        positions = np.asarray(track["Positions"], dtype=float)
        while (
            complete.b_next_index < times.size
            and times[complete.b_next_index] <= now + 1e-9
        ):
            index = complete.b_next_index
            if times[index] > complete.times[-1] + 1e-6:
                complete.times.append(float(times[index]))
                complete.positions.append(positions[index].copy())
            complete.b_next_index += 1

    def complete_tracks(self) -> List[Dict]:
        results: List[Dict] = []
        for complete in self.completed_tracks:
            times = np.asarray(complete.times, dtype=float)
            positions = np.asarray(complete.positions, dtype=float)
            order = np.argsort(times)
            times = times[order]
            positions = positions[order]
            keep = np.concatenate([[True], np.diff(times) > 1e-6])
            times = times[keep]
            positions = positions[keep]
            velocities = (
                np.gradient(positions, times, axis=0)
                if times.size >= 2
                else np.zeros_like(positions)
            )
            results.append(
                {
                    "GlobalID": complete.global_id,
                    "ExitJunction": complete.exit_junction,
                    "ArrivalJunction": complete.arrival_junction,
                    "ExitTrackID": complete.exit_track_id,
                    "ArrivalTrackID": complete.arrival_track_id,
                    "Stage": complete.stage,
                    "Category": complete.category,
                    "Closed": complete.closed,
                    "Times": times,
                    "Positions": positions,
                    "Velocities": velocities,
                    "JoinGapStart": complete.join_gap_start,
                    "JoinGapEnd": complete.join_gap_end,
                    "GapIntervals": complete.gap_intervals,
                }
            )
        return results

    def global_tracks(self) -> List[Dict]:
        """把相邻路口段按共享的路口轨迹串成全图轨迹。"""
        segments = self.complete_tracks()
        if not segments:
            return []

        by_start = {
            (
                segment["ExitJunction"],
                segment["Category"],
                segment["ExitTrackID"],
            ): segment
            for segment in segments
        }
        by_end = {
            (
                segment["ArrivalJunction"],
                segment["Category"],
                segment["ArrivalTrackID"],
            ): segment
            for segment in segments
        }

        visited = set()
        results: List[Dict] = []
        for segment in segments:
            head_key = (
                segment["ExitJunction"],
                segment["Category"],
                segment["ExitTrackID"],
            )
            if head_key in by_end:
                continue
            chain = [segment]
            visited.add(id(segment))
            current = segment
            while True:
                next_key = (
                    current["ArrivalJunction"],
                    current["Category"],
                    current["ArrivalTrackID"],
                )
                nxt = by_start.get(next_key)
                if nxt is None or id(nxt) in visited:
                    break
                chain.append(nxt)
                visited.add(id(nxt))
                current = nxt
            results.append(self._merge_chain(chain))

        for segment in segments:
            if id(segment) not in visited:
                results.append(self._merge_chain([segment]))
        return results

    @staticmethod
    def _merge_chain(chain: List[Dict]) -> Dict:
        times = np.concatenate([segment["Times"] for segment in chain])
        positions = np.concatenate(
            [segment["Positions"] for segment in chain], axis=0
        )
        order = np.argsort(times)
        times = times[order]
        positions = positions[order]
        keep = np.concatenate([[True], np.diff(times) > 1e-6])
        times = times[keep]
        positions = positions[keep]
        velocities = (
            np.gradient(positions, times, axis=0)
            if times.size >= 2
            else np.zeros_like(positions)
        )
        first = chain[0]
        last = chain[-1]
        gaps = [
            gap
            for segment in chain
            for gap in segment.get("GapIntervals", [])
        ]
        return {
            "GlobalID": (
                f"j{first['ExitJunction']}-{first['ExitTrackID']}"
                f"_j{last['ArrivalJunction']}-{last['ArrivalTrackID']}"
            ),
            "ExitJunction": first["ExitJunction"],
            "ArrivalJunction": last["ArrivalJunction"],
            "ExitTrackID": first["ExitTrackID"],
            "ArrivalTrackID": last["ArrivalTrackID"],
            "Category": first["Category"],
            "Stage": 2,
            "Closed": True,
            "Times": times,
            "Positions": positions,
            "Velocities": velocities,
            "JoinGapStart": first["JoinGapStart"],
            "JoinGapEnd": last["JoinGapEnd"],
            "GapIntervals": gaps,
        }

    def expire(self, now: float) -> None:
        for track in self.tracks:
            if track.status != "waiting":
                continue
            if track.wait_start is None:
                track.wait_start = track.t
            if now - track.wait_start > self.config.wait_timeout:
                track.status = "lost"
        self.tracks = [
            track for track in self.tracks if track.status != "lost"
        ]

    def blind_states(self, now: float) -> List[BlindState]:
        """盲区目标在 now 时刻的冻结状态与不确定区域。

        对外只输出最后已知状态和 ``U_t``，不输出轨迹级预测。
        """
        states: List[BlindState] = []
        for track in self.tracks:
            if track.status not in ("predicting", "waiting"):
                continue
            age = max(now - track.exit_event.state.timestamp, 0.0)
            _, v_max = speed_bounds(self.config, track.category)
            s_e, _ = track.corridor.project(
                track.exit_event.state.position
            )
            s_min = max(0.0, s_e - v_max * age)
            s_max = min(track.entry_s, s_e + v_max * age)
            states.append(
                BlindState(
                    track_id=track.exit_event.track_id,
                    junction=track.junction,
                    category=track.category,
                    corridor_id=track.corridor.corridor_id,
                    timestamp=float(now),
                    last_position=np.asarray(
                        track.exit_event.state.position, dtype=float
                    ).copy(),
                    last_velocity=np.asarray(
                        track.exit_event.state.velocity, dtype=float
                    ).copy(),
                    last_acceleration=np.asarray(
                        track.exit_event.state.acceleration, dtype=float
                    ).copy(),
                    s_min=float(s_min),
                    s_max=float(s_max),
                    l_max=float(self.config.max_lateral_offset),
                )
            )
        return states

    def predictions(self) -> List[GapPrediction]:
        results: List[GapPrediction] = []
        for track in self.tracks:
            if track.status != "matched" or not track.times:
                continue
            times = np.asarray(track.times, dtype=float)
            positions = np.asarray(track.positions, dtype=float)
            velocities = np.asarray(track.velocities, dtype=float)
            order = np.argsort(times)
            times = times[order]
            positions = positions[order]
            velocities = velocities[order]
            keep = np.concatenate([[True], np.diff(times) > 1e-6])
            times = times[keep]
            positions = positions[keep]
            velocities = velocities[keep]
            results.append(
                GapPrediction(
                    corridor_id=track.corridor.corridor_id,
                    stage=2,
                    t_start=float(times[0]),
                    t_end=float(times[-1]),
                    times=times,
                    positions=positions,
                    velocities=velocities,
                    s=np.zeros(times.size),
                    lateral=np.zeros(times.size),
                    track_id=track.exit_event.track_id,
                    category=track.category,
                )
            )
        return results
