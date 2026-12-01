"""CARLA 通用工具：天气、屋顶选择、无人机占位 actor（兼容路径）。

正式采集使用 HUTB 内嵌 AirSim 的 `airsim.drone`（见 airsim_backend.py）。
本文件里的 `pick_uav_blueprint`/`spawn_uav_actor` 只在
`--uav-backend placeholder` 时作为无 AirSim 环境的占位。
"""

from __future__ import annotations

import math
from typing import Optional

import carla
import numpy as np

try:  # 兼容 `python uav/xxx.py` 和 `python -m uav.xxx`
    from . import config_uav as C
except ImportError:  # pragma: no cover - 脚本直接运行时走这里
    import config_uav as C  # type: ignore


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def smoothstep(value: float) -> float:
    x = clamp(value, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def set_sunny_weather(world: carla.World) -> dict:
    """设置晴天天气，返回实际写入的参数。

    HUTB 的 WeatherParameters 可能比标准 CARLA 多/少字段，因此逐项
    setattr，而不是用字典解包构造。
    """
    weather = carla.WeatherParameters()
    applied = {}
    for key, value in C.SUNNY_WEATHER.items():
        if hasattr(weather, key):
            setattr(weather, key, value)
            applied[key] = value
    world.set_weather(weather)
    return applied


def pick_uav_blueprint(blueprint_library: carla.BlueprintLibrary,
                       blueprint_id: Optional[str] = None) -> carla.ActorBlueprint:
    """选择一个小型车辆作为无人机占位 actor。

    HUTB/CARLA 没有原生多旋翼蓝图。这里优先选择小型两轮车/微型车，
    关闭物理后由脚本逐帧设置 Transform，视觉上作为一个空中目标。
    """
    if blueprint_id:
        bp = blueprint_library.find(blueprint_id)
        if bp.has_attribute("role_name"):
            bp.set_attribute("role_name", "uav_0")
        return bp

    vehicle_bps = list(blueprint_library.filter("vehicle.*"))
    if not vehicle_bps:
        raise RuntimeError("蓝图库中没有 vehicle.*，无法创建无人机占位 actor")

    preferred = (
        "vespa",
        "omafiets",
        "bike",
        "motorcycle",
        "isetta",
        "microlino",
        "carlacola",
        "mini",
    )
    for keyword in preferred:
        for bp in vehicle_bps:
            if keyword in bp.id:
                if bp.has_attribute("role_name"):
                    bp.set_attribute("role_name", "uav_0")
                return bp

    bp = vehicle_bps[0]
    if bp.has_attribute("role_name"):
        bp.set_attribute("role_name", "uav_0")
    return bp


def transform_to_matrix(transform: carla.Transform) -> np.ndarray:
    """返回 local -> world 的 4x4 齐次矩阵。"""
    return np.asarray(transform.get_matrix(), dtype=np.float64)


def find_rooftop(world: carla.World,
                 target: Optional[carla.Location] = None,
                 max_distance: float = 250.0) -> Optional[dict]:
    """自动寻找一个适合部署传感器的屋顶。

    策略：在目标点附近筛选面积较大的建筑，取建筑包围盒顶部作为屋顶，
    传感器放在建筑水平中心、屋顶上方 0.8 m。找不到时返回 None，调用方
    应提示用户传 `--sensor-location`。
    """
    try:
        bbs = world.get_level_bbs(carla.CityObjectLabel.Buildings)
    except Exception:
        return None
    if not bbs:
        return None

    if target is None:
        try:
            spawn_points = world.get_map().get_spawn_points()
        except Exception:
            spawn_points = []
        if spawn_points:
            target = carla.Location(
                x=float(np.mean([p.location.x for p in spawn_points])),
                y=float(np.mean([p.location.y for p in spawn_points])),
                z=0.0,
            )
        else:
            target = carla.Location(x=0.0, y=0.0, z=0.0)

    candidates = []
    for bb in bbs:
        extent = bb.extent
        top = float(bb.location.z + extent.z)
        area = float(4.0 * extent.x * extent.y)
        # 过滤地面/道路包围盒、过矮或过高的建筑。
        if extent.z < 2.0 or top < 6.0 or top > 90.0 or area < 80.0:
            continue
        distance = math.hypot(bb.location.x - target.x,
                              bb.location.y - target.y)
        if distance > max_distance:
            continue
        # 大屋顶优先，但不要离目标太远。
        score = area / (1.0 + distance / 100.0)
        candidates.append({
            "location": bb.location,
            "extent": extent,
            "top": top,
            "area": area,
            "distance": distance,
            "score": score,
        })

    if not candidates:
        return None

    best = max(candidates, key=lambda item: item["score"])
    sensor_x = float(best["location"].x)
    sensor_y = float(best["location"].y)
    roof_z = float(best["top"])

    dx = float(target.x) - sensor_x
    dy = float(target.y) - sensor_y
    if math.hypot(dx, dy) < 5.0:
        yaw = 0.0
    else:
        yaw = math.degrees(math.atan2(dy, dx))

    return {
        "sensor_location": (sensor_x, sensor_y, roof_z + 0.8),
        "roof_z": roof_z,
        "sensor_yaw": yaw,
        "building_location": (float(best["location"].x),
                              float(best["location"].y),
                              float(best["location"].z)),
        "building_extent": (float(best["extent"].x),
                            float(best["extent"].y),
                            float(best["extent"].z)),
        "building_area": float(best["area"]),
        "target": (float(target.x), float(target.y), float(target.z)),
    }


def spawn_uav_actor(world: carla.World,
                    blueprint: carla.ActorBlueprint,
                    base_transform: carla.Transform) -> carla.Actor:
    """在屋顶附近生成占位 actor，关闭物理，失败时向上尝试。

    注意：生成后 actor 不会自由落体，位置完全由调用方每帧设置。
    """
    last_error: Optional[Exception] = None
    for dz in (0.0, 2.0, 5.0, 10.0):
        for df in (0.0, 3.0, -3.0):
            location = carla.Location(
                x=base_transform.location.x + df * math.cos(
                    math.radians(base_transform.rotation.yaw)),
                y=base_transform.location.y + df * math.sin(
                    math.radians(base_transform.rotation.yaw)),
                z=base_transform.location.z + dz,
            )
            transform = carla.Transform(location, base_transform.rotation)
            actor = world.try_spawn_actor(blueprint, transform)
            if actor is not None:
                try:
                    actor.set_simulate_physics(False)
                except Exception:
                    pass
                return actor
            last_error = RuntimeError(
                f"try_spawn_actor 失败：location={location} blueprint={blueprint.id}"
            )
    raise RuntimeError(f"无法生成无人机占位 actor：{last_error}")


def destroy_actor(actor: Optional[carla.Actor]) -> None:
    if actor is None:
        return
    try:
        actor.destroy()
    except Exception:
        pass


def destroy_sensor(sensor: Optional[carla.Sensor]) -> None:
    if sensor is None:
        return
    try:
        sensor.stop()
    except Exception:
        pass
    try:
        sensor.destroy()
    except Exception:
        pass
