"""AirSim 多旋翼后端：驱动 HUTB 内嵌的真实无人机 actor。

HUTB 的 AirSim 模式会生成一个 CARLA actor（type_id=`airsim.drone`），
但该 actor 的位姿由 AirSim 拥有，直接调用 CARLA `set_transform` 不会生效；
必须使用 AirSim RPC `simSetVehiclePose`。

坐标关系（加载地图后自动标定）：

    p_carla = offset + diag(1, 1, -1) @ p_ned

即：
    x_ned = x_carla - offset_x
    y_ned = y_carla - offset_y
    z_ned = -(z_carla - offset_z)

俯仰/滚转/偏航角与 CARLA 的 Rotation 同名同号，直接传给
`airsim.to_quaternion(pitch, roll, yaw)`（弧度）。

注意：本模块用 `simSetVehiclePose` 做逐帧运动学定位，而不是 AirSim
飞控的 `moveToPositionAsync`。原因是采集要求 20 FPS、500 帧可复现的
固定轨迹和真值，运动学定位更稳定；它移动的仍是 HUTB 内嵌的真实
`airsim.drone`，LiDAR/相机看到的是该无人机的网格，而不是车辆占位。
"""

from __future__ import annotations

import math
from typing import Any

import carla
import numpy as np

try:
    from . import config_uav as C
except ImportError:  # pragma: no cover - 脚本直接运行
    import config_uav as C  # type: ignore


def import_airsim():
    """延迟导入 AirSim，给出可操作的错误提示。"""
    try:
        import airsim  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "无法导入 airsim。请使用与 HUTB 匹配的 pyapi310，并把纯 Python "
            "msgpack/msgpackrpc/tornado 加入 PYTHONPATH；运行示例见 "
            "uav/README.md 的“AirSim 环境”一节。"
        ) from exc
    return airsim


class AirSimDrone:
    """封装一架 HUTB 内嵌 AirSim 多旋翼。"""

    def __init__(self,
                 world: carla.World,
                 host: str = C.AIRSIM_HOST,
                 port: int = C.AIRSIM_PORT,
                 vehicle_name: str = C.AIRSIM_VEHICLE_NAME,
                 actor_type: str = C.AIRSIM_DRONE_ACTOR_TYPE,
                 timeout: float = C.AIRSIM_CONNECT_TIMEOUT):
        self.world = world
        self.host = str(host)
        self.port = int(port)
        self.vehicle_name = str(vehicle_name)
        self.actor_type = str(actor_type)
        self.airsim = import_airsim()

        # AirSim 与 CARLA 是两个 RPC 端口；连接前必须已经 load_world，
        # 否则 AirSim 的 RPC 线程会在换图时卡住。
        self.client = self.airsim.MultirotorClient(
            ip=self.host, port=self.port, timeout_value=float(timeout)
        )
        self.client.confirmConnection()

        actors = list(world.get_actors().filter(self.actor_type))
        if not actors:
            raise RuntimeError(
                f"当前 CARLA 世界没有 {self.actor_type} actor。请确认 HUTB 以 "
                f"AirSim 模式启动（SimMode=Multirotor、SimWorldGameMode），并且 "
                f"已经先加载 {C.MAP_NAME}。"
            )
        if len(actors) > 1:
            raise RuntimeError(
                f"当前世界有 {len(actors)} 个 {self.actor_type} actor；本场景只允许一架。"
            )
        self.actor = actors[0]
        self.initial_transform = self.actor.get_transform()
        self.initial_pose = self.client.simGetVehiclePose(
            vehicle_name=self.vehicle_name
        )
        self.offset = self._calibrate_offset(
            self.initial_transform, self.initial_pose
        )

        box = self.actor.bounding_box
        self.bbox_size = (
            float(2.0 * box.extent.x),
            float(2.0 * box.extent.y),
            float(2.0 * box.extent.z),
        )
        print(
            f"[AirSim] 无人机 actor={self.actor.id} type={self.actor.type_id} "
            f"vehicle={self.vehicle_name} size={self.bbox_size} "
            f"ned_offset={tuple(round(float(v), 4) for v in self.offset)}"
        )

    @staticmethod
    def _calibrate_offset(transform: carla.Transform,
                          pose: Any) -> np.ndarray:
        location = transform.location
        position = pose.position
        return np.array([
            float(location.x) - float(position.x_val),
            float(location.y) - float(position.y_val),
            float(location.z) + float(position.z_val),
        ], dtype=np.float64)

    def carla_to_ned(self, transform: carla.Transform) -> tuple[float, float, float]:
        """CARLA 世界坐标 -> AirSim NED 位置。"""
        location = transform.location
        return (
            float(location.x) - float(self.offset[0]),
            float(location.y) - float(self.offset[1]),
            -(float(location.z) - float(self.offset[2])),
        )

    def set_transform(self, transform: carla.Transform,
                      ignore_collision: bool = True) -> None:
        """把真实无人机移动到 CARLA 位姿；下一帧由 AirSim 更新 actor。"""
        x, y, z = self.carla_to_ned(transform)
        rotation = transform.rotation
        orientation = self.airsim.to_quaternion(
            math.radians(float(rotation.pitch)),
            math.radians(float(rotation.roll)),
            math.radians(float(rotation.yaw)),
        )
        self.client.simSetVehiclePose(
            self.airsim.Pose(
                self.airsim.Vector3r(float(x), float(y), float(z)),
                orientation,
            ),
            bool(ignore_collision),
            vehicle_name=self.vehicle_name,
        )

    def get_transform(self) -> carla.Transform:
        """读取 actor 当前实际位姿（tick 之后调用）。"""
        return self.actor.get_transform()

    def park_far(self, reference: carla.Location,
                 distance: float = 1000.0,
                 below: float = 100.0) -> carla.Transform:
        """把无人机移到传感器视场外，供静态背景扫描使用。"""
        target = carla.Transform(
            carla.Location(
                x=float(reference.x) + float(distance),
                y=float(reference.y) + float(distance),
                z=float(reference.z) - float(below),
            ),
            carla.Rotation(pitch=0.0, yaw=0.0, roll=0.0),
        )
        self.set_transform(target)
        return target

    def restore_initial(self) -> None:
        """尽量把无人机放回连接时位姿；失败不影响已采集数据。"""
        try:
            self.client.simSetVehiclePose(
                self.initial_pose, True, vehicle_name=self.vehicle_name
            )
        except Exception:
            pass

    def meta(self) -> dict:
        """写入 sensor_meta.json 的 uav 段。"""
        initial = self.initial_transform
        position = self.initial_pose.position
        return {
            "backend": "airsim",
            "blueprint": self.actor.type_id,
            "actor_id": int(self.actor.id),
            "vehicle_name": self.vehicle_name,
            "size": [float(v) for v in self.bbox_size],
            "motion": "simSetVehiclePose（逐帧设置 CARLA 位姿，忽略碰撞）",
            "note": (
                "使用 HUTB 内嵌 AirSim 多旋翼；位姿由 AirSim RPC 设置，"
                "真值读取 CARLA actor 的实际 Transform。"
            ),
            "airsim": {
                "host": self.host,
                "port": self.port,
                "vehicle_name": self.vehicle_name,
            },
            "ned_to_carla": {
                "offset_xyz": [float(v) for v in self.offset],
                "linear": [[1.0, 0.0, 0.0],
                           [0.0, 1.0, 0.0],
                           [0.0, 0.0, -1.0]],
                "note": "p_carla = offset + diag(1,1,-1) @ p_ned；姿态角同名同号",
            },
            "initial_carla": {
                "x": float(initial.location.x),
                "y": float(initial.location.y),
                "z": float(initial.location.z),
                "pitch": float(initial.rotation.pitch),
                "yaw": float(initial.rotation.yaw),
                "roll": float(initial.rotation.roll),
            },
            "initial_ned": {
                "x": float(position.x_val),
                "y": float(position.y_val),
                "z": float(position.z_val),
            },
            "takeoff_time": float(C.TAKEOFF_TIME),
            "cruise_height": float(C.CRUISE_HEIGHT),
        }

    def close(self) -> None:
        """AirSim actor 由仿真器管理，不能 destroy；这里只解除引用。"""
        self.actor = None  # type: ignore[assignment]
