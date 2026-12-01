"""在 Town01_Opt 晴天场景中采集无人机 LiDAR + 相机数据。

用法（先启动 AirSim 模式的 HUTB/CARLA 服务）：
    cd multi_obj_track
    python uav/collect_data_uav.py --town Town01_Opt --frames 500

默认流程：
1. 连接 CARLA，加载 Town01_Opt，设置晴天、20 FPS 同步模式；
2. 连接 HUTB 内嵌 AirSim，找到唯一的 `airsim.drone`（Drone1）；
3. 自动寻找一个屋顶，部署上仰 LiDAR 和 RGB 相机；
4. 先采一段无无人机静态帧（用于离线静态背景图）；
5. 每帧用 AirSim `simSetVehiclePose` 把真实无人机设置到平滑三维航迹，
   采集 500 帧 .npy 点云、.jpg 图像、truths.csv、frames.jsonl、
   sensor_meta.json。真值读取 CARLA actor 的实际 Transform。

注意：AirSim 的 `simSetVehiclePose` 是运动学定位，不驱动物理飞控；它移动
的是 HUTB 内嵌的真实 `airsim.drone` actor。需要无 AirSim 的兼容路径时
可加 `--uav-backend placeholder` 退回小型车辆占位。
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import carla

try:
    from . import config_uav as C
    from .airsim_backend import AirSimDrone
    from .carla_utils import (
        destroy_actor,
        destroy_sensor,
        find_rooftop,
        pick_uav_blueprint,
        set_sunny_weather,
        spawn_uav_actor,
    )
    from .io_utils import ensure_dir, save_json
    from .trajectory import UAVTrajectory
except ImportError:  # pragma: no cover - 脚本直接运行
    import config_uav as C  # type: ignore
    from airsim_backend import AirSimDrone  # type: ignore
    from carla_utils import (  # type: ignore
        destroy_actor,
        destroy_sensor,
        find_rooftop,
        pick_uav_blueprint,
        set_sunny_weather,
        spawn_uav_actor,
    )
    from io_utils import ensure_dir, save_json  # type: ignore
    from trajectory import UAVTrajectory  # type: ignore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Town01_Opt 无人机数据采集")
    parser.add_argument("--host", default=C.CARLA_HOST)
    parser.add_argument("--port", type=int, default=C.CARLA_PORT)
    parser.add_argument("--town", default=C.MAP_NAME)
    parser.add_argument("--output-dir", default=str(C.DATA_DIR))
    parser.add_argument("--frames", type=int, default=C.NUM_FRAMES,
                        help="保存的成对 LiDAR/相机帧数，默认 500")
    parser.add_argument("--fps", type=float, default=C.FPS)
    parser.add_argument("--static-frames", type=int, default=C.STATIC_FRAMES,
                        help="无无人机静态帧数；0 表示不采")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--uav-backend", choices=("airsim", "placeholder"),
                        default="airsim",
                        help="airsim=使用 HUTB 内嵌 Drone1；placeholder=旧版小型车辆占位")
    parser.add_argument("--airsim-host", default=C.AIRSIM_HOST)
    parser.add_argument("--airsim-port", type=int, default=C.AIRSIM_PORT)
    parser.add_argument("--airsim-vehicle", default=C.AIRSIM_VEHICLE_NAME)
    parser.add_argument("--uav-blueprint", default=None,
                        help="仅 placeholder 模式使用；默认自动选小型车辆")
    parser.add_argument("--sensor-location", nargs=3, type=float, default=None,
                        metavar=("X", "Y", "Z"),
                        help="手动指定传感器世界坐标；不指定则自动找屋顶")
    parser.add_argument("--roof-z", type=float, default=None,
                        help="手动指定屋顶高程；通常由 --sensor-location 推导")
    parser.add_argument("--sensor-yaw", type=float, default=None,
                        help="屋顶传感器朝向（度）")
    parser.add_argument("--keep-world-settings", action="store_true",
                        help="结束后不恢复 world settings，便于调试")
    return parser.parse_args()


def drain_queue(q: queue.Queue) -> None:
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            return


def wait_for_pair(q: queue.Queue, timeout: float = 10.0,
                  min_frame: Optional[int] = None):
    """等待同一 CARLA frame 的 LiDAR + 相机数据。

    按 frame ID 配对，避免上一帧残留数据与当前帧错配；
    `min_frame` 用于丢弃 tick 之前积压的旧数据。
    """
    lidar_by_frame: dict[int, object] = {}
    camera_by_frame: dict[int, object] = {}
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            name, data = q.get(timeout=0.05)
        except queue.Empty:
            continue
        frame = int(data.frame)
        if min_frame is not None and frame < int(min_frame):
            continue
        if name == "lidar":
            lidar_by_frame[frame] = data
        elif name == "camera":
            camera_by_frame[frame] = data
        common = sorted(set(lidar_by_frame) & set(camera_by_frame))
        if common:
            frame = common[0]
            return lidar_by_frame[frame], camera_by_frame[frame]
    return None, None


def save_lidar_npy(lidar_data, index: int, out_dir: Path) -> str:
    points = np.frombuffer(lidar_data.raw_data, dtype=np.float32)
    points = np.reshape(points, (len(points) // 4, 4)).astype(np.float32)
    path = out_dir / f"{index:06d}.npy"
    np.save(path, points)
    return str(path)


def save_camera_jpg(camera_data, image_path: Path) -> None:
    image = np.frombuffer(camera_data.raw_data, dtype=np.uint8)
    image = np.reshape(image, (camera_data.height, camera_data.width, 4))
    image = np.ascontiguousarray(image[:, :, :3])
    image_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(image_path), image)


def camera_intrinsics(width: int, height: int, fov: float) -> list[list[float]]:
    fx = width / (2.0 * math.tan(math.radians(fov) / 2.0))
    fy = fx
    cx = width / 2.0
    cy = height / 2.0
    return [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]


def build_sensor_meta(args, world, roof_info: dict, sensor_location,
                      sensor_yaw: float, roof_z: float,
                      lidar_tf, camera_tf, uav_info: dict,
                      lidar_attrs: dict, camera_attrs: dict) -> dict:
    camera_matrix = np.asarray(camera_tf.get_matrix(), dtype=np.float64)
    try:
        # CARLA 相机坐标 -> 光学坐标（x 右、y 下、z 前）。
        world_to_camera = (
            np.asarray(C.CAMERA_LOCAL_TO_OPTICAL, dtype=np.float64)
            @ np.linalg.inv(camera_matrix)
        )
    except np.linalg.LinAlgError:
        world_to_camera = np.asarray(
            C.CAMERA_LOCAL_TO_OPTICAL, dtype=np.float64
        )

    width = int(camera_attrs["image_size_x"])
    height = int(camera_attrs["image_size_y"])
    fov = float(camera_attrs["fov"])
    return {
        "map": args.town,
        "weather_name": C.WEATHER_NAME,
        "weather": dict(C.SUNNY_WEATHER),
        "fps": float(args.fps),
        "dt": 1.0 / float(args.fps),
        "num_frames_requested": int(args.frames),
        "static_frames_requested": int(args.static_frames),
        "sensor": {
            "location": [float(sensor_location.x),
                         float(sensor_location.y),
                         float(sensor_location.z)],
            "roof_z": float(roof_z),
            "yaw": float(sensor_yaw),
            "pitch": float(C.LIDAR_PITCH),
            "roof": roof_info,
        },
        "lidar": {
            "type": "sensor.lidar.ray_cast",
            "to_world": np.asarray(lidar_tf.get_matrix(), dtype=np.float64).tolist(),
            "pitch": float(C.LIDAR_PITCH),
            "yaw": float(sensor_yaw),
            "attrs": lidar_attrs,
            "point_columns": ["x", "y", "z", "intensity"],
        },
        "camera": {
            "type": "sensor.camera.rgb",
            "name": "front_camera",
            "to_world": camera_matrix.tolist(),
            "world_to_camera": world_to_camera.tolist(),
            "world_to_camera_frame": "optical_x_right_y_down_z_forward",
            "camera_local_to_optical": [
                list(row) for row in C.CAMERA_LOCAL_TO_OPTICAL
            ],
            "K": camera_intrinsics(width, height, fov),
            "width": width,
            "height": height,
            "fov": fov,
            "pitch": float(camera_tf.rotation.pitch),
            "yaw": float(camera_tf.rotation.yaw),
            "yaw_offset": float(C.CAMERA_YAW_OFFSET),
            "attrs": camera_attrs,
        },
        "uav": dict(uav_info),
    }


def main() -> int:
    args = parse_args()
    if args.frames <= 0:
        raise SystemExit("--frames 必须大于 0")
    if args.fps <= 0:
        raise SystemExit("--fps 必须大于 0")

    output_dir = ensure_dir(Path(args.output_dir))
    lidar_dir = ensure_dir(output_dir / "lidar")
    camera_dir = ensure_dir(output_dir / "camera" / "front_camera")
    static_dir = ensure_dir(output_dir / "static" / "lidar")

    print(f"[UAV] 连接 CARLA {args.host}:{args.port}")
    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)
    world = client.load_world(args.town)
    original_settings = world.get_settings()

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 1.0 / float(args.fps)
    settings.no_rendering_mode = False
    world.apply_settings(settings)

    sensors = []
    uav = None
    uav_backend: Optional[AirSimDrone] = None
    uav_bp = None
    uav_info: dict = {}
    uav_size = tuple(C.UAV_SIZE)
    try:
        # 必须先 load_world 再连接 AirSim；反过来会在换图时卡住 AirSim RPC。
        if args.uav_backend == "airsim":
            print(f"[UAV] 连接 AirSim {args.airsim_host}:{args.airsim_port} "
                  f"vehicle={args.airsim_vehicle}")
            uav_backend = AirSimDrone(
                world,
                host=args.airsim_host,
                port=args.airsim_port,
                vehicle_name=args.airsim_vehicle,
            )
            uav_info = uav_backend.meta()
            uav_size = tuple(float(v) for v in uav_backend.bbox_size)

        world.tick()
        weather = set_sunny_weather(world)
        print(f"[UAV] 地图={args.town} 天气=晴 {weather}")

        # --- 选择屋顶/传感器位置 ------------------------------------------------
        spawn_points = world.get_map().get_spawn_points()
        if spawn_points:
            target = carla.Location(
                x=float(np.mean([p.location.x for p in spawn_points])),
                y=float(np.mean([p.location.y for p in spawn_points])),
                z=0.0,
            )
        else:
            target = carla.Location(0.0, 0.0, 0.0)

        if args.sensor_location is not None:
            sensor_location = carla.Location(
                x=float(args.sensor_location[0]),
                y=float(args.sensor_location[1]),
                z=float(args.sensor_location[2]),
            )
            roof_z = (float(args.roof_z) if args.roof_z is not None
                      else sensor_location.z - 0.8)
            sensor_yaw = float(args.sensor_yaw) if args.sensor_yaw is not None else 0.0
            roof_info = {"manual": True,
                         "sensor_location": list(args.sensor_location)}
        else:
            roof = find_rooftop(world, target=target)
            if roof is None:
                raise RuntimeError(
                    "自动找屋顶失败。请用 --sensor-location X Y Z 手动指定屋顶传感器位置。"
                )
            sensor_location = carla.Location(
                x=roof["sensor_location"][0],
                y=roof["sensor_location"][1],
                z=roof["sensor_location"][2],
            )
            roof_z = float(roof["roof_z"])
            sensor_yaw = float(roof["sensor_yaw"])
            if args.sensor_yaw is not None:
                sensor_yaw = float(args.sensor_yaw)
            roof_info = roof
        print(f"[UAV] 传感器位置={sensor_location} roof_z={roof_z:.2f} "
              f"yaw={sensor_yaw:.2f}")

        lidar_tf = carla.Transform(
            sensor_location,
            carla.Rotation(pitch=float(C.LIDAR_PITCH),
                           yaw=float(sensor_yaw), roll=0.0),
        )
        camera_tf = carla.Transform(
            carla.Location(x=sensor_location.x,
                           y=sensor_location.y,
                           z=sensor_location.z + C.CAMERA_HEIGHT_OFFSET),
            carla.Rotation(pitch=float(C.CAMERA_PITCH),
                           yaw=float(sensor_yaw + C.CAMERA_YAW_OFFSET),
                           roll=0.0),
        )

        # --- 创建传感器 --------------------------------------------------------
        blueprint_library = world.get_blueprint_library()
        lidar_bp = blueprint_library.find("sensor.lidar.ray_cast")
        lidar_attrs = dict(C.LIDAR_ATTRS)
        lidar_attrs["rotation_frequency"] = str(float(args.fps))
        for key, value in lidar_attrs.items():
            if lidar_bp.has_attribute(key):
                lidar_bp.set_attribute(key, value)

        camera_bp = blueprint_library.find("sensor.camera.rgb")
        camera_attrs = dict(C.CAMERA_ATTRS)
        for key, value in camera_attrs.items():
            if camera_bp.has_attribute(key):
                camera_bp.set_attribute(key, value)

        sensor_queue: queue.Queue = queue.Queue()
        lidar_sensor = world.spawn_actor(lidar_bp, lidar_tf)
        camera_sensor = world.spawn_actor(camera_bp, camera_tf)
        sensors.extend([lidar_sensor, camera_sensor])
        lidar_sensor.listen(lambda data: sensor_queue.put(("lidar", data)))
        camera_sensor.listen(lambda data: sensor_queue.put(("camera", data)))
        print("[UAV] LiDAR + 相机已创建")

        if args.uav_backend == "placeholder":
            uav_bp = pick_uav_blueprint(blueprint_library, args.uav_blueprint)
            uav_info = {
                "backend": "placeholder",
                "blueprint": uav_bp.id,
                "size": [float(v) for v in C.UAV_SIZE],
                "motion": "set_transform（关闭物理，逐帧设置）",
                "note": "无 AirSim 环境下的兼容占位，不是正式无人机数据",
                "takeoff_time": float(C.TAKEOFF_TIME),
                "cruise_height": float(C.CRUISE_HEIGHT),
            }
        meta = build_sensor_meta(
            args, world, roof_info, sensor_location, sensor_yaw, roof_z,
            lidar_tf, camera_tf, uav_info, lidar_attrs, camera_attrs,
        )
        meta["static_scan_dir"] = str(static_dir.relative_to(output_dir))
        save_json(output_dir / "sensor_meta.json", meta)

        # --- 静态背景扫描（无无人机） -----------------------------------------
        static_saved = 0
        if args.static_frames > 0:
            if uav_backend is not None:
                parked = uav_backend.park_far(sensor_location)
                print(f"[UAV] 静态扫描期间把 AirSim 无人机移至视场外："
                      f"({parked.location.x:.1f}, {parked.location.y:.1f}, "
                      f"{parked.location.z:.1f})")
            print(f"[UAV] 采集 {args.static_frames} 帧静态背景 ...")
            for index in range(args.static_frames):
                pair = None
                for attempt in range(3):
                    drain_queue(sensor_queue)
                    frame_id = int(world.tick())
                    lidar_data, camera_data = wait_for_pair(
                        sensor_queue, timeout=5.0, min_frame=frame_id
                    )
                    if lidar_data is not None and camera_data is not None:
                        pair = (lidar_data, camera_data)
                        break
                    print(f"[UAV] 静态帧 {index} 第 {attempt + 1} 次等待超时，"
                          f"继续 tick 重试")
                if pair is None:
                    print(f"[UAV] 静态帧 {index} 超时，跳过")
                    continue
                lidar_data, camera_data = pair
                save_lidar_npy(lidar_data, static_saved, static_dir)
                static_saved += 1
            print(f"[UAV] 静态背景保存 {static_saved} 帧")
        meta["static_frames_saved"] = int(static_saved)
        save_json(output_dir / "sensor_meta.json", meta)

        # --- 把无人机放到航迹起点 ---------------------------------------------
        trajectory = UAVTrajectory(
            sensor_location=sensor_location,
            sensor_yaw=sensor_yaw,
            roof_z=roof_z,
        )
        initial_pose = trajectory.state(1.0 / float(args.fps))
        if uav_backend is not None:
            uav_backend.set_transform(initial_pose.transform)
            print(f"[UAV] AirSim 无人机 actor={uav_backend.actor.id} "
                  f"已放到起飞点 {initial_pose.position}")
        else:
            uav = spawn_uav_actor(world, uav_bp, initial_pose.transform)
            print(f"[UAV] 无人机占位 actor: {uav.id} ({uav_bp.id})")

        truth_path = output_dir / "truths.csv"
        manifest_path = output_dir / "frames.jsonl"
        truth_fields = [
            "frame", "timestamp", "sim_time",
            "x", "y", "z", "vx", "vy", "vz",
            "yaw", "pitch", "roll", "length", "width", "height",
            "lidar_timestamp", "camera_timestamp", "lidar_frame", "camera_frame",
        ]
        saved = 0
        step = 0
        dt = 1.0 / float(args.fps)
        start_wall = time.time()
        # 用仿真实际时间推进航迹，避免丢帧重试造成真值与画面错位。
        last_elapsed = float(
            world.get_snapshot().timestamp.elapsed_seconds
        )

        with truth_path.open("w", encoding="utf-8", newline="") as truth_file, \
                manifest_path.open("w", encoding="utf-8") as manifest_file:
            import csv
            writer = csv.DictWriter(truth_file, fieldnames=truth_fields)
            writer.writeheader()

            print(f"[UAV] 开始采集 {args.frames} 帧 ...")
            while saved < args.frames:
                sim_time = last_elapsed + dt
                pose = trajectory.state(sim_time)
                if uav_backend is not None:
                    uav_backend.set_transform(pose.transform)
                else:
                    uav.set_transform(pose.transform)

                drain_queue(sensor_queue)
                frame_id = int(world.tick())
                lidar_data, camera_data = wait_for_pair(
                    sensor_queue, timeout=5.0, min_frame=frame_id
                )
                step += 1
                last_elapsed = float(
                    world.get_snapshot().timestamp.elapsed_seconds
                )

                if lidar_data is None or camera_data is None:
                    print(f"[UAV] 帧超时（saved={saved}, step={step}），重试")
                    continue

                lidar_path = Path(save_lidar_npy(lidar_data, saved, lidar_dir))
                image_path = camera_dir / f"{saved:06d}.jpg"
                save_camera_jpg(camera_data, image_path)

                # 真值位置读取 tick 之后 actor 的实际 Transform；速度仍用
                # 解析航迹的速度（运动学定位下二者一致）。
                if uav_backend is not None:
                    actual = uav_backend.get_transform()
                elif uav is not None:
                    actual = uav.get_transform()
                else:
                    actual = pose.transform
                actual_location = actual.location
                actual_rotation = actual.rotation

                timestamp = float(lidar_data.timestamp)
                row = {
                    "frame": saved,
                    "timestamp": timestamp,
                    "sim_time": sim_time,
                    "x": float(actual_location.x),
                    "y": float(actual_location.y),
                    "z": float(actual_location.z),
                    "vx": float(pose.velocity[0]),
                    "vy": float(pose.velocity[1]),
                    "vz": float(pose.velocity[2]),
                    "yaw": float(actual_rotation.yaw),
                    "pitch": float(actual_rotation.pitch),
                    "roll": float(actual_rotation.roll),
                    "length": float(uav_size[0]),
                    "width": float(uav_size[1]),
                    "height": float(uav_size[2]),
                    "lidar_timestamp": float(lidar_data.timestamp),
                    "camera_timestamp": float(camera_data.timestamp),
                    "lidar_frame": int(lidar_data.frame),
                    "camera_frame": int(camera_data.frame),
                }
                writer.writerow(row)
                truth_file.flush()

                manifest_file.write(json.dumps({
                    "frame": saved,
                    "timestamp": timestamp,
                    "sim_time": sim_time,
                    "lidar_timestamp": float(lidar_data.timestamp),
                    "camera_timestamp": float(camera_data.timestamp),
                    "lidar": str(lidar_path.relative_to(output_dir)),
                    "camera": str(image_path.relative_to(output_dir)),
                }, ensure_ascii=False) + "\n")
                manifest_file.flush()

                saved += 1
                if saved % 25 == 0 or saved == args.frames:
                    elapsed = max(time.time() - start_wall, 1e-6)
                    print(f"[UAV] {saved}/{args.frames} 帧，"
                          f"{saved / elapsed:.2f} fps，saved={saved}")

        meta["num_frames_saved"] = int(saved)
        meta["collection_seconds"] = float(time.time() - start_wall)
        save_json(output_dir / "sensor_meta.json", meta)
        print(f"[UAV] 完成：{output_dir}，共 {saved} 帧")
        return 0

    finally:
        for sensor in sensors:
            destroy_sensor(sensor)
        if uav_backend is not None:
            uav_backend.restore_initial()
            uav_backend.close()
        # AirSim actor 由仿真器管理，不能 destroy；只有 placeholder 才销毁。
        destroy_actor(uav)
        if not args.keep_world_settings:
            try:
                world.apply_settings(original_settings)
            except Exception:
                pass


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n[UAV] 用户中断")
        raise SystemExit(130)
