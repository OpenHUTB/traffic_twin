"""离线复现：把 causal 轨迹在 Town01_Opt 中回放。

复现层是离线的，可以对轨迹做线性插值/平滑；它不会修改在线跟踪结果。
复现误差单独写出，评估时与在线跟踪指标分开。
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Optional

import numpy as np

import carla

try:
    from . import config_uav as C
    from .airsim_backend import AirSimDrone
    from .carla_utils import (
        destroy_actor,
        pick_uav_blueprint,
        set_sunny_weather,
        spawn_uav_actor,
    )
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
    from airsim_backend import AirSimDrone  # type: ignore
    from carla_utils import (  # type: ignore
        destroy_actor, pick_uav_blueprint, set_sunny_weather, spawn_uav_actor,
    )
    from io_utils import (  # type: ignore
        TruthIndex, ensure_dir, load_sensor_meta, load_tracks_mat,
        read_truths_csv, save_json,
    )


def interp_track(track: dict, timestamp: float) -> tuple[np.ndarray, np.ndarray]:
    times = np.asarray(track["timestamps"], dtype=np.float64)
    positions = np.asarray(track["positions"], dtype=np.float64)
    velocities = np.asarray(track["velocities"], dtype=np.float64)
    if timestamp <= times[0]:
        return positions[0].copy(), velocities[0].copy()
    if timestamp >= times[-1]:
        return positions[-1].copy(), velocities[-1].copy()
    index = int(np.searchsorted(times, timestamp, side="left"))
    index = max(1, min(index, len(times) - 1))
    t0, t1 = times[index - 1], times[index]
    ratio = 0.0 if t1 <= t0 else (timestamp - t0) / (t1 - t0)
    position = positions[index - 1] + ratio * (positions[index] - positions[index - 1])
    velocity = velocities[index - 1] + ratio * (velocities[index] - velocities[index - 1])
    return position, velocity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="无人机离线复现")
    parser.add_argument("--host", default=C.CARLA_HOST)
    parser.add_argument("--port", type=int, default=C.CARLA_PORT)
    parser.add_argument("--town", default=C.MAP_NAME)
    parser.add_argument("--data-dir", default=str(C.DATA_DIR))
    parser.add_argument("--tracks", default=None,
                        help="默认 <data-dir>/results/uavTracks_causal.mat")
    parser.add_argument("--out-dir", default=None,
                        help="默认 <data-dir>/results/replay")
    parser.add_argument("--dt", type=float, default=C.DT)
    parser.add_argument("--max-tracks", type=int, default=3)
    parser.add_argument("--track-id", type=int, default=None,
                        help="只复现指定 TrackID；默认按长度选主轨迹")
    parser.add_argument("--include-tentative", action="store_true")
    parser.add_argument("--uav-backend", choices=("auto", "airsim", "placeholder"),
                        default="auto",
                        help="auto=按 sensor_meta.json 的 uav.backend 选择")
    parser.add_argument("--airsim-host", default=C.AIRSIM_HOST)
    parser.add_argument("--airsim-port", type=int, default=C.AIRSIM_PORT)
    parser.add_argument("--airsim-vehicle", default=C.AIRSIM_VEHICLE_NAME)
    parser.add_argument("--uav-blueprint", default=None,
                        help="仅 placeholder 模式使用")
    parser.add_argument("--keep-world-settings", action="store_true")
    return parser.parse_args()


def resolve_backend(args, data_dir: Path) -> str:
    if args.uav_backend != "auto":
        return str(args.uav_backend)
    try:
        meta = load_sensor_meta(data_dir)
        uav_meta = meta.get("uav", {})
        backend = uav_meta.get("backend")
        if backend:
            return str(backend)
        # 兼容没有 backend 字段的旧数据：从 blueprint 推断。
        blueprint = str(uav_meta.get("blueprint", ""))
        return "airsim" if blueprint.startswith("airsim.") else "placeholder"
    except (FileNotFoundError, ValueError):
        return "airsim"


def main() -> int:
    args = parse_args()
    data_dir = Path(args.data_dir)
    tracks_path = Path(args.tracks) if args.tracks else (
        data_dir / "results" / "uavTracks_causal.mat"
    )
    out_dir = ensure_dir(Path(args.out_dir) if args.out_dir else
                         (data_dir / "results" / "replay"))

    backend = resolve_backend(args, data_dir)
    print(f"[replay] UAV backend={backend}")

    tracks = load_tracks_mat(tracks_path)
    if not args.include_tentative:
        selected = [track for track in tracks if track.get("confirmed")]
        if selected:
            tracks = selected
    if args.track_id is not None:
        tracks = [track for track in tracks
                  if int(track["track_id"]) == int(args.track_id)]
    tracks = tracks[:max(1, args.max_tracks)]
    if not tracks:
        raise RuntimeError(f"{tracks_path} 中没有可复现轨迹")
    if backend == "airsim" and len(tracks) > 1:
        # 场景里只有一架真实无人机，无法同时复现多条轨迹；选最长的主轨迹。
        tracks.sort(key=lambda item: len(item["timestamps"]), reverse=True)
        print(f"[replay] AirSim 只有一架无人机，选择最长 TrackID="
              f"{tracks[0]['track_id']}（其余不参与本次复现）")
        tracks = tracks[:1]

    truth_path = data_dir / "truths.csv"
    truths = read_truths_csv(truth_path)
    truth_index = TruthIndex(truths)
    if not truths:
        print(f"[replay] 警告：{truth_path} 不存在或为空，只记录轨迹/复现误差")

    print(f"[replay] 连接 CARLA {args.host}:{args.port}")
    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)
    world = client.load_world(args.town)
    original_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = float(args.dt)
    settings.no_rendering_mode = False
    world.apply_settings(settings)

    actors = []
    uav_backend: Optional[AirSimDrone] = None
    try:
        # 同样必须先 load_world 再连接 AirSim。
        if backend == "airsim":
            print(f"[replay] 连接 AirSim {args.airsim_host}:{args.airsim_port} "
                  f"vehicle={args.airsim_vehicle}")
            uav_backend = AirSimDrone(
                world,
                host=args.airsim_host,
                port=args.airsim_port,
                vehicle_name=args.airsim_vehicle,
            )
        world.tick()
        set_sunny_weather(world)
        blueprint_library = world.get_blueprint_library()
        blueprint = (None if uav_backend is not None
                     else pick_uav_blueprint(blueprint_library, args.uav_blueprint))

        for track in tracks:
            first_position = np.asarray(track["positions"][0], dtype=np.float64)
            first_velocity = np.asarray(track["velocities"][0], dtype=np.float64)
            yaw = (math.degrees(math.atan2(first_velocity[1], first_velocity[0]))
                   if np.linalg.norm(first_velocity[:2]) > 0.2 else 0.0)
            base = carla.Transform(
                carla.Location(x=float(first_position[0]),
                               y=float(first_position[1]),
                               z=float(first_position[2])),
                carla.Rotation(pitch=0.0, yaw=float(yaw), roll=0.0),
            )
            if uav_backend is not None:
                uav_backend.set_transform(base)
                actor = None
                print(f"[replay] 使用 AirSim 无人机 actor="
                      f"{uav_backend.actor.id} TrackID={track['track_id']}，"
                      f"起点={first_position}")
            else:
                actor = spawn_uav_actor(world, blueprint, base)
                print(f"[replay] 生成 TrackID={track['track_id']} actor={actor.id}，"
                      f"起点={first_position}")
            actors.append((track, actor))

        start = min(float(track["timestamps"][0]) for track, _ in actors)
        end = max(float(track["timestamps"][-1]) for track, _ in actors)
        steps = int(round((end - start) / max(float(args.dt), 1e-6))) + 1
        steps = max(1, steps)

        csv_path = out_dir / "replay_errors.csv"
        errors_track = []
        errors_truth = []
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            fieldnames = [
                "step", "timestamp", "track_id",
                "replay_x", "replay_y", "replay_z",
                "track_x", "track_y", "track_z",
                "truth_x", "truth_y", "truth_z",
                "err_track", "err_truth",
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            print(f"[replay] 回放 {steps} 步，时间 {start:.3f}..{end:.3f}s")
            for step in range(steps):
                timestamp = start + step * float(args.dt)
                # 与采集时一致：先设置无人机位姿，再 tick 推进仿真。
                for track, actor in actors:
                    position, velocity = interp_track(track, timestamp)
                    yaw = (math.degrees(math.atan2(velocity[1], velocity[0]))
                           if np.linalg.norm(velocity[:2]) > 0.2 else 0.0)
                    transform = carla.Transform(
                        carla.Location(x=float(position[0]),
                                       y=float(position[1]),
                                       z=float(position[2])),
                        carla.Rotation(pitch=0.0, yaw=float(yaw), roll=0.0),
                    )
                    if uav_backend is not None:
                        uav_backend.set_transform(transform)
                    else:
                        actor.set_transform(transform)
                world.tick()
                for track, actor in actors:
                    position, velocity = interp_track(track, timestamp)
                    if uav_backend is not None:
                        location = uav_backend.get_transform().location
                    else:
                        location = actor.get_location()
                    replay = np.array([location.x, location.y, location.z],
                                      dtype=np.float64)
                    err_track = float(np.linalg.norm(replay - position))
                    errors_track.append(err_track)

                    truth_position = truth_index.position(timestamp)
                    if truth_position is None:
                        truth_position = np.array([np.nan, np.nan, np.nan])
                        err_truth: Optional[float] = None
                    else:
                        err_truth = float(np.linalg.norm(replay - truth_position))
                        errors_truth.append(err_truth)

                    writer.writerow({
                        "step": step,
                        "timestamp": timestamp,
                        "track_id": int(track["track_id"]),
                        "replay_x": float(replay[0]),
                        "replay_y": float(replay[1]),
                        "replay_z": float(replay[2]),
                        "track_x": float(position[0]),
                        "track_y": float(position[1]),
                        "track_z": float(position[2]),
                        "truth_x": float(truth_position[0]),
                        "truth_y": float(truth_position[1]),
                        "truth_z": float(truth_position[2]),
                        "err_track": err_track,
                        "err_truth": "" if err_truth is None else err_truth,
                    })
                if (step + 1) % 50 == 0 or step + 1 == steps:
                    print(f"[replay] {step + 1}/{steps}")

        summary = {
            "tracks": str(tracks_path),
            "backend": backend,
            "num_tracks": len(actors),
            "steps": steps,
            "dt": float(args.dt),
            "mean_track_error": float(np.mean(errors_track)) if errors_track else None,
            "max_track_error": float(np.max(errors_track)) if errors_track else None,
            "mean_truth_error": float(np.mean(errors_truth)) if errors_truth else None,
            "rmse_truth_error": (float(np.sqrt(np.mean(np.square(errors_truth))))
                                 if errors_truth else None),
            "max_truth_error": float(np.max(errors_truth)) if errors_truth else None,
            "csv": str(csv_path),
            "note": "复现误差独立于在线跟踪指标；复现层可做插值/平滑",
        }
        save_json(out_dir / "replay_summary.json", summary)
        print(f"[replay] 完成：{csv_path}，summary={summary}")
        return 0

    finally:
        if uav_backend is not None:
            uav_backend.restore_initial()
            uav_backend.close()
        # AirSim actor 由仿真器管理；只销毁 placeholder。
        for _, actor in actors:
            destroy_actor(actor)
        if not args.keep_world_settings:
            try:
                world.apply_settings(original_settings)
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
