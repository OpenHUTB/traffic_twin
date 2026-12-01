"""内嵌 AirSim 无人机的平滑起飞/巡航航迹。

航迹只用解析函数生成，便于同时得到位置、速度、加速度和姿态参考。
采集时通过 `simSetVehiclePose` 把真实 `airsim.drone` 设置到该航迹上。
坐标约定与 CARLA 一致：x 前、y 左、z 上；`sensor_yaw` 是屋顶 LiDAR
朝向，航迹在该朝向上向前展开。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import carla
import numpy as np

try:
    from . import config_uav as C
    from .carla_utils import clamp, smoothstep
except ImportError:  # pragma: no cover
    import config_uav as C  # type: ignore
    from carla_utils import clamp, smoothstep  # type: ignore


@dataclass
class UAVState:
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    yaw: float
    pitch: float
    roll: float
    transform: carla.Transform
    bbox_size: tuple[float, float, float]

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.velocity))


class UAVTrajectory:
    """从屋顶起飞、爬升到巡航高度，然后做平滑三维机动。"""

    def __init__(self,
                 sensor_location,
                 sensor_yaw: float,
                 roof_z: float,
                 takeoff_time: float = C.TAKEOFF_TIME,
                 cruise_height: float = C.CRUISE_HEIGHT):
        if hasattr(sensor_location, "x"):
            sensor_location = [sensor_location.x, sensor_location.y,
                               sensor_location.z]
        self.sensor_location = np.asarray(sensor_location, dtype=np.float64)
        self.sensor_yaw = float(sensor_yaw)
        self.roof_z = float(roof_z)
        self.takeoff_time = float(takeoff_time)
        self.cruise_height = float(cruise_height)

        yaw_rad = math.radians(self.sensor_yaw)
        self.forward = np.array([math.cos(yaw_rad), math.sin(yaw_rad), 0.0])
        self.right = np.array([-math.sin(yaw_rad), math.cos(yaw_rad), 0.0])

    def position(self, t: float) -> np.ndarray:
        """返回 t 时刻的世界坐标位置。"""
        t = max(0.0, float(t))
        if t <= self.takeoff_time:
            u = smoothstep(t / max(self.takeoff_time, 1e-6))
            forward = C.TAKEOFF_FORWARD_OFFSET + 12.0 * u
            lateral = 0.0
            z = self.roof_z + C.TAKEOFF_CLIMB_OFFSET + (
                self.cruise_height - C.TAKEOFF_CLIMB_OFFSET
            ) * u
        else:
            s = t - self.takeoff_time
            # s=0 时与起飞段终点连续：forward=15, lateral=0, z=roof+35。
            forward = 15.0 + 45.0 * (1.0 - math.cos(0.10 * s))
            lateral = 28.0 * math.sin(0.14 * s)
            z = self.roof_z + self.cruise_height + 8.0 * math.sin(0.10 * s)

        xy = self.sensor_location[:2] + self.forward[:2] * forward + self.right[:2] * lateral
        return np.array([xy[0], xy[1], z], dtype=np.float64)

    def _derivatives(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        eps = 0.01
        if t <= eps:
            p0 = self.position(0.0)
            p1 = self.position(eps)
            p = self.position(t)
            velocity = (p1 - p0) / eps
            acceleration = np.zeros(3, dtype=np.float64)
        else:
            p0 = self.position(t - eps)
            p1 = self.position(t + eps)
            p = self.position(t)
            velocity = (p1 - p0) / (2.0 * eps)
            acceleration = (p1 - 2.0 * p + p0) / (eps * eps)
        return p, velocity, acceleration

    def state(self, t: float) -> UAVState:
        """返回 t 时刻的位置、速度、加速度、姿态和 CARLA Transform。"""
        position, velocity, acceleration = self._derivatives(max(0.0, float(t)))
        speed_xy = float(np.linalg.norm(velocity[:2]))

        if speed_xy < 0.3:
            yaw = self.sensor_yaw
        else:
            yaw = math.degrees(math.atan2(velocity[1], velocity[0]))

        horizontal_speed = float(np.linalg.norm(velocity[:2]))
        pitch = math.degrees(math.atan2(velocity[2], max(horizontal_speed, 1e-6))) * 0.5
        pitch = clamp(pitch, -20.0, 20.0)

        lateral_accel = float(np.dot(acceleration, self.right))
        roll = clamp(-2.0 * lateral_accel, -12.0, 12.0)

        transform = carla.Transform(
            carla.Location(x=float(position[0]),
                           y=float(position[1]),
                           z=float(position[2])),
            carla.Rotation(pitch=float(pitch), yaw=float(yaw), roll=float(roll)),
        )
        return UAVState(
            position=position,
            velocity=velocity,
            acceleration=acceleration,
            yaw=float(yaw),
            pitch=float(pitch),
            roll=float(roll),
            transform=transform,
            bbox_size=tuple(C.UAV_SIZE),
        )
