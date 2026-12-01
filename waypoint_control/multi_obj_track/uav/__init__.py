"""无人机目标在线跟踪与离线复现模块。

本包与 `multi_obj_track` 下其他场景（路口、公园）保持相同的 CARLA 采集
约定：20 FPS、同步模式、LiDAR + RGB 相机。区别在于传感器部署在屋顶，
目标是一架从屋顶起飞的无人机：直接使用 HUTB 内嵌 AirSim 的
`airsim.drone`（Drone1），通过 `simSetVehiclePose` 驱动。

数据流严格分成两段：

1. 在线跟踪（causal）：逐帧读取 LiDAR，逐帧聚类，JPDA 递推更新，
   当前帧只使用当前帧和过去帧，不读取真值，也不使用未来帧。
2. 离线复现：读取已经保存的 causal 轨迹，在 CARLA 中回放；复现层可以
   做插值/平滑，但不能反过来修改跟踪结果。
"""

__all__ = ["config_uav"]
