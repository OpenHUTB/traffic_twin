"""在线 JPDA 3D 跟踪器（因果递推）。

状态向量：[x, y, z, vx, vy, vz]，匀速模型 + 过程噪声。
每一帧只做：predict(当前时间) -> 用当前帧量测 update。不做全轨迹平滑、
不做全局选轨、不读取未来帧和真值。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

try:
    from .saluki_frontend import Measurement
except ImportError:  # pragma: no cover
    from saluki_frontend import Measurement  # type: ignore


@dataclass
class Track:
    track_id: int
    x: np.ndarray
    P: np.ndarray
    timestamp: float
    hits: int = 1
    misses: int = 0
    age: int = 0
    score: float = 0.0
    confirmed: bool = False
    history: list[dict] = field(default_factory=list)
    last_features: dict = field(default_factory=dict)
    # 最近一次真正关联到量测的时间；用于区分“本帧有观测”和“纯预测外推”。
    last_observed_time: Optional[float] = None

    @property
    def position(self) -> np.ndarray:
        return self.x[:3]

    @property
    def velocity(self) -> np.ndarray:
        return self.x[3:]


class JPDA3D:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tracks: list[Track] = []
        self.next_id = 1
        self._last_update_time: Optional[float] = None

    # ------------------------------------------------------------------
    # 运动模型
    # ------------------------------------------------------------------
    @staticmethod
    def _F(dt: float) -> np.ndarray:
        F = np.eye(6, dtype=np.float64)
        F[0:3, 3:6] = np.eye(3, dtype=np.float64) * dt
        return F

    def _Q(self, dt: float) -> np.ndarray:
        q = float(self.cfg.accel_std) ** 2
        I = np.eye(3, dtype=np.float64)
        Q = np.zeros((6, 6), dtype=np.float64)
        Q[0:3, 0:3] = q * (dt ** 4) / 4.0 * I
        Q[0:3, 3:6] = q * (dt ** 3) / 2.0 * I
        Q[3:6, 0:3] = q * (dt ** 3) / 2.0 * I
        Q[3:6, 3:6] = q * (dt ** 2) * I
        return Q

    @staticmethod
    def _H() -> np.ndarray:
        H = np.zeros((3, 6), dtype=np.float64)
        H[0:3, 0:3] = np.eye(3, dtype=np.float64)
        return H

    # ------------------------------------------------------------------
    # 预测
    # ------------------------------------------------------------------
    def predict(self, timestamp: float) -> None:
        for track in self.tracks:
            dt = float(timestamp) - float(track.timestamp)
            if dt <= 0:
                continue
            F = self._F(dt)
            Q = self._Q(dt)
            track.x = F @ track.x
            track.P = F @ track.P @ F.T + Q
            track.timestamp = float(timestamp)
            track.age += 1
        self._last_update_time = float(timestamp)

    # ------------------------------------------------------------------
    # 更新
    # ------------------------------------------------------------------
    def update(self, measurements: list[Measurement], timestamp: float) -> None:
        timestamp = float(timestamp)
        if not self.tracks:
            self._birth(measurements, timestamp, assoc_prob=None)
            return

        if not measurements:
            for track in self.tracks:
                self._mark_missed(track, timestamp)
            self._remove_dead()
            return

        track_cands = self._build_candidates(measurements)
        try:
            if (len(self.tracks) > self.cfg.max_jpda_tracks
                    or len(measurements) > self.cfg.max_jpda_meas):
                raise RuntimeError("JPDA 规模过大，使用逐 track PDA 回退")
            events = self._joint_events(track_cands, len(measurements))
        except RuntimeError:
            self._independent_update(track_cands, timestamp)
            self._remove_dead()
            return

        if not events:
            for track in self.tracks:
                self._mark_missed(track, timestamp)
            self._remove_dead()
            return

        log_weights = np.asarray([item[1] for item in events], dtype=np.float64)
        max_log = float(np.max(log_weights))
        weights = np.exp(log_weights - max_log)
        total = float(np.sum(weights))
        if not np.isfinite(total) or total <= 0:
            for track in self.tracks:
                self._mark_missed(track, timestamp)
            self._remove_dead()
            return
        weights /= total

        n_tracks = len(self.tracks)
        n_meas = len(measurements)
        betas = np.zeros((n_tracks, n_meas), dtype=np.float64)
        beta0 = np.zeros(n_tracks, dtype=np.float64)
        for weight, (assoc, _) in zip(weights, events):
            for track_index, meas_index in enumerate(assoc):
                if meas_index is None:
                    beta0[track_index] += weight
                else:
                    betas[track_index, int(meas_index)] += weight

        for track_index, track in enumerate(self.tracks):
            cand_betas = np.asarray(
                [betas[track_index, int(cand["j"])]
                 for cand in track_cands[track_index]],
                dtype=np.float64,
            )
            self._apply_update(
                track,
                track_cands[track_index],
                measurements,
                beta0[track_index],
                cand_betas,
                timestamp,
            )

        assoc_prob = betas.sum(axis=0) if n_tracks else np.zeros(n_meas)
        self._birth(measurements, timestamp, assoc_prob=assoc_prob)
        self._remove_dead()

    def _build_candidates(self, measurements: list[Measurement]) -> list[list[dict]]:
        H = self._H()
        all_cands = []
        for track in self.tracks:
            HPHt = H @ track.P @ H.T
            cands = []
            for meas_index, measurement in enumerate(measurements):
                S = HPHt + measurement.R
                S = 0.5 * (S + S.T) + np.eye(3) * 1e-9
                det = float(np.linalg.det(S))
                if not np.isfinite(det) or det <= 0:
                    continue
                S_inv = np.linalg.inv(S)
                innovation = measurement.z - H @ track.x
                d2 = float(innovation.T @ S_inv @ innovation)
                if d2 > self.cfg.gate_chi2:
                    continue
                log_likelihood = (
                    -0.5 * d2
                    - 0.5 * math.log(det)
                    - 1.5 * math.log(2.0 * math.pi)
                )
                cands.append({
                    "j": meas_index,
                    "y": innovation,
                    "S": S,
                    "S_inv": S_inv,
                    "d2": d2,
                    "log_likelihood": log_likelihood,
                    "likelihood": math.exp(max(log_likelihood, -700.0)),
                    "score": float(measurement.score),
                    "measurement": measurement,
                })
            all_cands.append(cands)
        return all_cands

    def _joint_events(self, track_cands: list[list[dict]],
                      n_meas: int) -> list[tuple[list[Optional[int]], float]]:
        n_tracks = len(track_cands)
        log_pd = math.log(max(float(self.cfg.pd), 1e-12))
        log_not_pd = math.log(max(1.0 - float(self.cfg.pd), 1e-12))
        log_lambda = math.log(max(float(self.cfg.clutter_density), 1e-12))
        events: list[tuple[list[Optional[int]], float]] = []
        cap = int(self.cfg.max_jpda_events)

        def recurse(track_index: int, used: frozenset, assoc: list[Optional[int]],
                    log_weight: float) -> None:
            if len(events) > cap:
                raise RuntimeError("JPDA 联合事件数超过上限")
            if track_index == n_tracks:
                n_assoc = sum(1 for item in assoc if item is not None)
                log_clutter = max(0, n_meas - n_assoc) * log_lambda
                events.append((assoc.copy(), log_weight + log_clutter))
                return

            # 当前 track 未关联任何量测
            recurse(track_index + 1, used, assoc + [None],
                    log_weight + log_not_pd)
            # 当前 track 关联一个候选量测
            for cand in track_cands[track_index]:
                meas_index = int(cand["j"])
                if meas_index in used:
                    continue
                recurse(
                    track_index + 1,
                    used | {meas_index},
                    assoc + [meas_index],
                    log_weight + log_pd + cand["log_likelihood"],
                )

        recurse(0, frozenset(), [], 0.0)
        return events

    def _independent_update(self, track_cands: list[list[dict]],
                            timestamp: float) -> None:
        """JPDA 规模过大时的逐 track PDA 回退；仍然只使用当前帧量测。"""
        log_not_pd = math.log(max(1.0 - float(self.cfg.pd), 1e-12))
        log_lambda = math.log(max(float(self.cfg.clutter_density), 1e-12))
        log_pd = math.log(max(float(self.cfg.pd), 1e-12))
        for track, cands in zip(self.tracks, track_cands):
            if not cands:
                self._mark_missed(track, timestamp)
                continue
            log_weights = [log_not_pd]
            for cand in cands:
                log_weights.append(log_pd + cand["log_likelihood"] - log_lambda)
            log_weights = np.asarray(log_weights, dtype=np.float64)
            max_log = float(np.max(log_weights))
            weights = np.exp(log_weights - max_log)
            weights /= float(np.sum(weights))
            beta0 = float(weights[0])
            betas = weights[1:]
            self._apply_update(track, cands, [cand["measurement"] for cand in cands],
                               beta0, betas, timestamp)

    def _apply_update(self, track: Track, cands: list[dict],
                      measurements: list[Measurement],
                      beta0: float, betas: np.ndarray,
                      timestamp: float) -> None:
        H = self._H()
        P_pred = track.P.copy()
        delta = np.zeros(6, dtype=np.float64)
        terms = []
        assoc_mass = float(np.sum(betas))

        for cand, beta in zip(cands, betas):
            beta = float(beta)
            if beta <= 0:
                continue
            K = P_pred @ H.T @ cand["S_inv"]
            Ky = K @ cand["y"]
            delta += beta * Ky
            terms.append((cand, beta, K, Ky))

        P_new = float(beta0) * P_pred
        for cand, beta, K, Ky in terms:
            P_new += beta * (P_pred - K @ cand["S"] @ K.T)
            P_new += beta * np.outer(Ky, Ky)
        P_new -= np.outer(delta, delta)
        P_new = 0.5 * (P_new + P_new.T)
        # 数值保护：PDA 近似在极端 beta 下可能出现极小的负特征值。
        min_eigenvalue = float(np.min(np.linalg.eigvalsh(P_new)))
        if min_eigenvalue < 1e-9:
            P_new += np.eye(6) * (1e-9 - min_eigenvalue)

        track.x = track.x + delta
        track.P = P_new
        track.timestamp = float(timestamp)

        if assoc_mass > 0:
            track.last_observed_time = float(timestamp)
            weighted_score = sum(
                beta * cand["score"] for cand, beta in zip(cands, betas)
                if beta > 0
            ) / max(assoc_mass, 1e-12)
            track.score = 0.7 * track.score + 0.3 * float(weighted_score)
            best_index = int(np.argmax(betas))
            if betas[best_index] > 0:
                track.last_features = dict(cands[best_index]["measurement"].features)
        else:
            track.score *= 0.98

        if assoc_mass >= 0.5:
            track.hits += 1
            track.misses = 0
        else:
            track.misses += 1

        track.confirmed = (
            track.hits >= int(self.cfg.confirm_hits)
            and track.score >= float(self.cfg.track_score_threshold)
        )
        track.history.append({
            "timestamp": float(timestamp),
            "position": track.x[:3].copy(),
            "velocity": track.x[3:].copy(),
            "score": float(track.score),
            "confirmed": bool(track.confirmed),
        })

    def _mark_missed(self, track: Track, timestamp: float) -> None:
        track.misses += 1
        track.score *= 0.98
        track.timestamp = float(timestamp)
        track.confirmed = (
            track.hits >= int(self.cfg.confirm_hits)
            and track.score >= float(self.cfg.track_score_threshold)
        )
        track.history.append({
            "timestamp": float(timestamp),
            "position": track.x[:3].copy(),
            "velocity": track.x[3:].copy(),
            "score": float(track.score),
            "confirmed": bool(track.confirmed),
        })

    def _birth(self, measurements: list[Measurement], timestamp: float,
               assoc_prob: Optional[np.ndarray]) -> None:
        if not measurements:
            return
        probs = (np.zeros(len(measurements), dtype=np.float64)
                 if assoc_prob is None else np.asarray(assoc_prob))
        for meas_index, measurement in enumerate(measurements):
            if len(self.tracks) >= int(self.cfg.max_tracks):
                break
            if measurement.score < float(self.cfg.measurement_score_threshold):
                continue
            if probs.size > meas_index and probs[meas_index] >= float(
                    self.cfg.birth_assoc_threshold):
                continue
            P = np.zeros((6, 6), dtype=np.float64)
            P[0:3, 0:3] = measurement.R
            P[3:6, 3:6] = np.eye(3) * float(self.cfg.initial_vel_std) ** 2
            x = np.zeros(6, dtype=np.float64)
            x[0:3] = measurement.z
            track = Track(
                track_id=self.next_id,
                x=x,
                P=P,
                timestamp=float(timestamp),
                hits=1,
                misses=0,
                age=0,
                score=float(measurement.score),
                confirmed=False,
                last_features=dict(measurement.features),
                last_observed_time=float(timestamp),
            )
            track.history.append({
                "timestamp": float(timestamp),
                "position": track.x[:3].copy(),
                "velocity": track.x[3:].copy(),
                "score": float(track.score),
                "confirmed": False,
            })
            self.tracks.append(track)
            self.next_id += 1

    def _remove_dead(self) -> None:
        self.tracks = [
            track for track in self.tracks
            if track.misses < int(self.cfg.delete_misses)
        ]
