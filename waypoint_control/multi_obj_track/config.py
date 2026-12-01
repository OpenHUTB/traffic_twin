import carla


class IntersectionConfig:
    def __init__(self, ego_vehicle_position, camera_positions):
        self.ego_vehicle_position = ego_vehicle_position
        self.camera_positions = camera_positions


# 每张地图的目标路口配置：
#   vehicle_weights       车辆生成权重（总和为 1，按权重分配车辆数）
#   pedestrian_junctions  行人目标路口列表（按列表轮询均分）
junction_configurations = {
    "HutbCarlaCity": {
        # 沿用原来的比例；2121 与 config 里的 road_intersection_1 对齐
        "vehicle_weights": {2121: 0.3, 398: 0.2, 576: 0.2, 626: 0.1, 510: 0.2},
        "pedestrian_junctions": [2121, 398, 576, 626, 510],
    },
    "baidutest2test": {
        # 353、88、134、899、3893 五个路口，比例 1:1:1:1:1
        "vehicle_weights": {353: 0.2, 88: 0.2, 134: 0.2, 899: 0.2, 3893: 0.2},
        "pedestrian_junctions": [353, 88, 134, 899, 3893],
    },
}


def get_junction_config(map_name):
    """按地图名获取目标路口配置，兼容 CARLA 的 /Game/.../Map 路径。"""
    name = map_name.rsplit('/', 1)[-1]
    if name.endswith('.umap'):
        name = name[:-5]
    if name not in junction_configurations:
        raise ValueError(
            f"地图 {name} 未配置目标路口，请在 config.py 的 junction_configurations 中添加")
    return junction_configurations[name]


town_configurations = {
    "Town01": {
        "road_intersection_1": IntersectionConfig(
            carla.Transform(carla.Location(x=90, y=59, z=0.98), carla.Rotation(pitch=0, yaw=90, roll=0)),
            {
                "back_camera": carla.Transform(carla.Location(x=90, y=52, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-90, roll=0)),
                "front_camera": carla.Transform(carla.Location(x=90, y=66, z=3.6),
                                                carla.Rotation(pitch=0, yaw=90, roll=0)),
                "right_camera": carla.Transform(carla.Location(x=86, y=52, z=3.6),
                                                carla.Rotation(pitch=0, yaw=-180, roll=0)),
                "front_right_camera": carla.Transform(carla.Location(x=86, y=66, z=3.6),
                                                      carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "left_camera": carla.Transform(carla.Location(x=94, y=52, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-0, roll=0)),
                "front_left_camera": carla.Transform(carla.Location(x=94, y=66, z=3.6),
                                                     carla.Rotation(pitch=0, yaw=-0, roll=0))
            }
        ),
        "road_intersection_2": IntersectionConfig(
            carla.Transform(carla.Location(x=336, y=197, z=0.98), carla.Rotation(pitch=0, yaw=90, roll=0)),
            {
                "back_camera": carla.Transform(carla.Location(x=336, y=190, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-90, roll=0)),
                "front_camera": carla.Transform(carla.Location(x=336, y=204, z=3.6),
                                                carla.Rotation(pitch=0, yaw=90, roll=0)),
                "right_camera": carla.Transform(carla.Location(x=332, y=190, z=3.6),
                                                carla.Rotation(pitch=0, yaw=-180, roll=0)),
                "front_right_camera": carla.Transform(carla.Location(x=332, y=204, z=3.6),
                                                      carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "left_camera": carla.Transform(carla.Location(x=340, y=190, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-0, roll=0)),
                "front_left_camera": carla.Transform(carla.Location(x=340, y=204, z=3.6),
                                                     carla.Rotation(pitch=0, yaw=-0, roll=0))
            }
        ),
        "road_intersection_3": IntersectionConfig(
            carla.Transform(carla.Location(x=336, y=328, z=0.98), carla.Rotation(pitch=0, yaw=90, roll=0)),
            {
                "back_camera": carla.Transform(carla.Location(x=336, y=321, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-90, roll=0)),
                "front_camera": carla.Transform(carla.Location(x=336, y=335, z=3.6),
                                                carla.Rotation(pitch=0, yaw=90, roll=0)),
                "right_camera": carla.Transform(carla.Location(x=332, y=321, z=3.6),
                                                carla.Rotation(pitch=0, yaw=-180, roll=0)),
                "front_right_camera": carla.Transform(carla.Location(x=332, y=335, z=3.6),
                                                      carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "left_camera": carla.Transform(carla.Location(x=340, y=321, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-0, roll=0)),
                "front_left_camera": carla.Transform(carla.Location(x=340, y=335, z=3.6),
                                                     carla.Rotation(pitch=0, yaw=-0, roll=0))
            }
        ),
        "road_intersection_4": IntersectionConfig(
            carla.Transform(carla.Location(x=336, y=59, z=0.98), carla.Rotation(pitch=0, yaw=90, roll=0)),
            {
                "back_camera": carla.Transform(carla.Location(x=336, y=52, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-90, roll=0)),
                "front_camera": carla.Transform(carla.Location(x=336, y=66, z=3.6),
                                                carla.Rotation(pitch=0, yaw=90, roll=0)),
                "right_camera": carla.Transform(carla.Location(x=332, y=52, z=3.6),
                                                carla.Rotation(pitch=0, yaw=-180, roll=0)),
                "front_right_camera": carla.Transform(carla.Location(x=332, y=66, z=3.6),
                                                      carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "left_camera": carla.Transform(carla.Location(x=340, y=52, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-0, roll=0)),
                "front_left_camera": carla.Transform(carla.Location(x=340, y=66, z=3.6),
                                                     carla.Rotation(pitch=0, yaw=-0, roll=0))
            }
        ),
        "road_intersection_5": IntersectionConfig(
            carla.Transform(carla.Location(x=90, y=197, z=0.98), carla.Rotation(pitch=0, yaw=90, roll=0)),
            {
                "back_camera": carla.Transform(carla.Location(x=90, y=190, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-90, roll=0)),
                "front_camera": carla.Transform(carla.Location(x=90, y=204, z=3.6),
                                                carla.Rotation(pitch=0, yaw=90, roll=0)),
                "right_camera": carla.Transform(carla.Location(x=86, y=190, z=3.6),
                                                carla.Rotation(pitch=0, yaw=-180, roll=0)),
                "front_right_camera": carla.Transform(carla.Location(x=86, y=204, z=3.6),
                                                      carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "left_camera": carla.Transform(carla.Location(x=94, y=190, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-0, roll=0)),
                "front_left_camera": carla.Transform(carla.Location(x=94, y=204, z=3.6),
                                                     carla.Rotation(pitch=0, yaw=-0, roll=0))
            }
        )
    },
    "Town10HD_Opt": {
        "road_intersection_1": IntersectionConfig(
            carla.Transform(carla.Location(x=-46, y=21, z=0.98), carla.Rotation(pitch=0, yaw=90, roll=0)),
            {
                "back_camera": carla.Transform(carla.Location(x=-46, y=14, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-90, roll=0)),
                "front_camera": carla.Transform(carla.Location(x=-46, y=28, z=3.6),
                                                carla.Rotation(pitch=0, yaw=90, roll=0)),
                "right_camera": carla.Transform(carla.Location(x=-50, y=14, z=3.6),
                                                carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "front_right_camera": carla.Transform(carla.Location(x=-50, y=28, z=3.6),
                                                      carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "left_camera": carla.Transform(carla.Location(x=-42, y=14, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-0, roll=0)),
                "front_left_camera": carla.Transform(carla.Location(x=-42, y=28, z=3.6),
                                                     carla.Rotation(pitch=0, yaw=-0, roll=0))
            }
        ),
        "road_intersection_2": IntersectionConfig(
            carla.Transform(carla.Location(x=104, y=21, z=0.98), carla.Rotation(pitch=0, yaw=90, roll=0)),
            {
                "back_camera": carla.Transform(carla.Location(x=104, y=14, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-90, roll=0)),
                "front_camera": carla.Transform(carla.Location(x=104, y=28, z=3.6),
                                                carla.Rotation(pitch=0, yaw=90, roll=0)),
                "right_camera": carla.Transform(carla.Location(x=100, y=14, z=3.6),
                                                carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "front_right_camera": carla.Transform(carla.Location(x=100, y=28, z=3.6),
                                                      carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "left_camera": carla.Transform(carla.Location(x=108, y=14, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-0, roll=0)),
                "front_left_camera": carla.Transform(carla.Location(x=108, y=28, z=3.6),
                                                     carla.Rotation(pitch=0, yaw=-0, roll=0))
            }
        ),
        "road_intersection_3": IntersectionConfig(
            carla.Transform(carla.Location(x=-106, y=21, z=0.98), carla.Rotation(pitch=0, yaw=90, roll=0)),
            {
                "back_camera": carla.Transform(carla.Location(x=-106, y=14, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-90, roll=0)),
                "front_camera": carla.Transform(carla.Location(x=-106, y=28, z=3.6),
                                                carla.Rotation(pitch=0, yaw=90, roll=0)),
                "right_camera": carla.Transform(carla.Location(x=-110, y=14, z=3.6),
                                                carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "front_right_camera": carla.Transform(carla.Location(x=-110, y=28, z=3.6),
                                                      carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "left_camera": carla.Transform(carla.Location(x=-102, y=14, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-0, roll=0)),
                "front_left_camera": carla.Transform(carla.Location(x=-102, y=28, z=3.6),
                                                     carla.Rotation(pitch=0, yaw=-0, roll=0))
            }
        ),
        "road_intersection_4": IntersectionConfig(
            carla.Transform(carla.Location(x=-46, y=-61, z=0.98), carla.Rotation(pitch=0, yaw=90, roll=0)),
            {
                "back_camera": carla.Transform(carla.Location(x=-46, y=-68, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-90, roll=0)),
                "front_camera": carla.Transform(carla.Location(x=-46, y=-54, z=3.6),
                                                carla.Rotation(pitch=0, yaw=90, roll=0)),
                "right_camera": carla.Transform(carla.Location(x=-50, y=-68, z=3.6),
                                                carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "front_right_camera": carla.Transform(carla.Location(x=-50, y=-54, z=3.6),
                                                      carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "left_camera": carla.Transform(carla.Location(x=-42, y=-68, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-0, roll=0)),
                "front_left_camera": carla.Transform(carla.Location(x=-42, y=-54, z=3.6),
                                                     carla.Rotation(pitch=0, yaw=-0, roll=0))
            }
        ),
        "road_intersection_5": IntersectionConfig(
            carla.Transform(carla.Location(x=-46, y=135, z=0.98), carla.Rotation(pitch=0, yaw=90, roll=0)),
            {
                "back_camera": carla.Transform(carla.Location(x=-46, y=128, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-90, roll=0)),
                "front_camera": carla.Transform(carla.Location(x=-46, y=142, z=3.6),
                                                carla.Rotation(pitch=0, yaw=90, roll=0)),
                "right_camera": carla.Transform(carla.Location(x=-50, y=128, z=3.6),
                                                carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "front_right_camera": carla.Transform(carla.Location(x=-50, y=142, z=3.6),
                                                      carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "left_camera": carla.Transform(carla.Location(x=-42, y=128, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-0, roll=0)),
                "front_left_camera": carla.Transform(carla.Location(x=-42, y=142, z=3.6),
                                                     carla.Rotation(pitch=0, yaw=-0, roll=0))
            }
        )
    },
    "HutbCarlaCity": {
        "road_intersection_1": IntersectionConfig(
            carla.Transform(carla.Location(x=-311, y=7.65, z=0.98), carla.Rotation(pitch=0, yaw=90, roll=0)),
            {
                "back_camera": carla.Transform(carla.Location(x=-311, y=0.65, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-90, roll=0)),
                "front_camera": carla.Transform(carla.Location(x=-311, y=14.65, z=3.6),
                                                carla.Rotation(pitch=0, yaw=90, roll=0)),
                "right_camera": carla.Transform(carla.Location(x=-315, y=0.65, z=3.6),
                                                carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "front_right_camera": carla.Transform(carla.Location(x=-315, y=14.65, z=3.6),
                                                      carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "left_camera": carla.Transform(carla.Location(x=-307, y=0.65, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-0, roll=0)),
                "front_left_camera": carla.Transform(carla.Location(x=-307, y=14.65, z=3.6),
                                                     carla.Rotation(pitch=0, yaw=-0, roll=0))
            }
        ),
        "road_intersection_2": IntersectionConfig(
            carla.Transform(carla.Location(x=-47, y=-543, z=0.98), carla.Rotation(pitch=0, yaw=90, roll=0)),
            {
                "back_camera": carla.Transform(carla.Location(x=-47, y=-550, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-90, roll=0)),
                "front_camera": carla.Transform(carla.Location(x=-47, y=-536, z=3.6),
                                                carla.Rotation(pitch=0, yaw=90, roll=0)),
                "right_camera": carla.Transform(carla.Location(x=-51, y=-550, z=3.6),
                                                carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "front_right_camera": carla.Transform(carla.Location(x=-51, y=-536, z=3.6),
                                                      carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "left_camera": carla.Transform(carla.Location(x=-43, y=-550, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-0, roll=0)),
                "front_left_camera": carla.Transform(carla.Location(x=-43, y=-536, z=3.6),
                                                     carla.Rotation(pitch=0, yaw=-0, roll=0))
            }
        ),
        "road_intersection_3": IntersectionConfig(
            carla.Transform(carla.Location(x=434, y=-16, z=0.98), carla.Rotation(pitch=0, yaw=90, roll=0)),
            {
                "back_camera": carla.Transform(carla.Location(x=434, y=-23, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-90, roll=0)),
                "front_camera": carla.Transform(carla.Location(x=434, y=-9, z=3.6),
                                                carla.Rotation(pitch=0, yaw=90, roll=0)),
                "right_camera": carla.Transform(carla.Location(x=430, y=-23, z=3.6),
                                                carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "front_right_camera": carla.Transform(carla.Location(x=430, y=-9, z=3.6),
                                                      carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "left_camera": carla.Transform(carla.Location(x=438, y=-23, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-0, roll=0)),
                "front_left_camera": carla.Transform(carla.Location(x=438, y=-9, z=3.6),
                                                     carla.Rotation(pitch=0, yaw=-0, roll=0))
            }
        ),
        "road_intersection_4": IntersectionConfig(
            carla.Transform(carla.Location(x=417, y=-364, z=0.98), carla.Rotation(pitch=0, yaw=90, roll=0)),
            {
                "back_camera": carla.Transform(carla.Location(x=417, y=-371, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-90, roll=0)),
                "front_camera": carla.Transform(carla.Location(x=417, y=-357, z=3.6),
                                                carla.Rotation(pitch=0, yaw=90, roll=0)),
                "right_camera": carla.Transform(carla.Location(x=413, y=-371, z=3.6),
                                                carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "front_right_camera": carla.Transform(carla.Location(x=413, y=-357, z=3.6),
                                                      carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "left_camera": carla.Transform(carla.Location(x=421, y=-371, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-0, roll=0)),
                "front_left_camera": carla.Transform(carla.Location(x=413, y=-357, z=3.6),
                                                     carla.Rotation(pitch=0, yaw=-0, roll=0))
            }
        ),
        "road_intersection_5": IntersectionConfig(
            carla.Transform(carla.Location(x=375, y=-574, z=0.98), carla.Rotation(pitch=0, yaw=90, roll=0)),
            {
                "back_camera": carla.Transform(carla.Location(x=375, y=-581, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-90, roll=0)),
                "front_camera": carla.Transform(carla.Location(x=375, y=-567, z=3.6),
                                                carla.Rotation(pitch=0, yaw=90, roll=0)),
                "right_camera": carla.Transform(carla.Location(x=371, y=-581, z=3.6),
                                                carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "front_right_camera": carla.Transform(carla.Location(x=371, y=-567, z=3.6),
                                                      carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "left_camera": carla.Transform(carla.Location(x=379, y=-581, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-0, roll=0)),
                "front_left_camera": carla.Transform(carla.Location(x=379, y=-567, z=3.6),
                                                     carla.Rotation(pitch=0, yaw=-0, roll=0))
            }
        )
    },
    # baidutest2test 是带高程的地图：353/88/134/899/3893 路口的路面 z 约为
    # 43.4/49.4/49.5/63.1/45.8 m。下面 ego 的 z = 路面高程 + 0.98，
    # 各相机的 z = 该相机位置的路面高程 + 3.6（不能再用平地图的 0.98/3.6）。
    "baidutest2test": {
        "road_intersection_1": IntersectionConfig(
            carla.Transform(carla.Location(x=82, y=48, z=44.36), carla.Rotation(pitch=0, yaw=90, roll=0)),
            {
                "back_camera": carla.Transform(carla.Location(x=82, y=41, z=47.49),
                                               carla.Rotation(pitch=0, yaw=-90, roll=0)),
                "front_camera": carla.Transform(carla.Location(x=82, y=55, z=47.00),
                                                carla.Rotation(pitch=0, yaw=90, roll=0)),
                "right_camera": carla.Transform(carla.Location(x=78, y=41, z=47.48),
                                                carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "front_right_camera": carla.Transform(carla.Location(x=78, y=55, z=47.44),
                                                      carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "left_camera": carla.Transform(carla.Location(x=86, y=41, z=47.00),
                                               carla.Rotation(pitch=0, yaw=-0, roll=0)),
                "front_left_camera": carla.Transform(carla.Location(x=86, y=55, z=46.99),
                                                     carla.Rotation(pitch=0, yaw=-0, roll=0))
            }
        ),
        "road_intersection_2": IntersectionConfig(
            carla.Transform(carla.Location(x=2, y=602, z=50.40), carla.Rotation(pitch=0, yaw=90, roll=0)),
            {
                "back_camera": carla.Transform(carla.Location(x=2, y=595, z=52.31),
                                               carla.Rotation(pitch=0, yaw=-90, roll=0)),
                "front_camera": carla.Transform(carla.Location(x=2, y=609, z=53.50),
                                                carla.Rotation(pitch=0, yaw=90, roll=0)),
                "right_camera": carla.Transform(carla.Location(x=-2, y=595, z=52.41),
                                                carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "front_right_camera": carla.Transform(carla.Location(x=-2, y=609, z=54.18),
                                                      carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "left_camera": carla.Transform(carla.Location(x=6, y=595, z=52.22),
                                               carla.Rotation(pitch=0, yaw=-0, roll=0)),
                "front_left_camera": carla.Transform(carla.Location(x=6, y=609, z=53.52),
                                                     carla.Rotation(pitch=0, yaw=-0, roll=0))
            }
        ),
        "road_intersection_3": IntersectionConfig(
            carla.Transform(carla.Location(x=837, y=99, z=50.47), carla.Rotation(pitch=0, yaw=90, roll=0)),
            {
                "back_camera": carla.Transform(carla.Location(x=837, y=92, z=53.22),
                                               carla.Rotation(pitch=0, yaw=-90, roll=0)),
                "front_camera": carla.Transform(carla.Location(x=837, y=106, z=53.08),
                                                carla.Rotation(pitch=0, yaw=90, roll=0)),
                "right_camera": carla.Transform(carla.Location(x=833, y=92, z=53.17),
                                                carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "front_right_camera": carla.Transform(carla.Location(x=833, y=106, z=53.13),
                                                      carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "left_camera": carla.Transform(carla.Location(x=841, y=92, z=53.22),
                                               carla.Rotation(pitch=0, yaw=-0, roll=0)),
                "front_left_camera": carla.Transform(carla.Location(x=841, y=106, z=53.09),
                                                     carla.Rotation(pitch=0, yaw=-0, roll=0))
            }
        ),
        "road_intersection_4": IntersectionConfig(
            carla.Transform(carla.Location(x=-590, y=-198, z=64.05), carla.Rotation(pitch=0, yaw=90, roll=0)),
            {
                "back_camera": carla.Transform(carla.Location(x=-590, y=-205, z=66.65),
                                               carla.Rotation(pitch=0, yaw=-90, roll=0)),
                "front_camera": carla.Transform(carla.Location(x=-590, y=-191, z=66.64),
                                                carla.Rotation(pitch=0, yaw=90, roll=0)),
                "right_camera": carla.Transform(carla.Location(x=-594, y=-205, z=66.66),
                                                carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "front_right_camera": carla.Transform(carla.Location(x=-594, y=-191, z=66.61),
                                                      carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "left_camera": carla.Transform(carla.Location(x=-586, y=-205, z=66.64),
                                               carla.Rotation(pitch=0, yaw=-0, roll=0)),
                "front_left_camera": carla.Transform(carla.Location(x=-586, y=-191, z=66.19),
                                                     carla.Rotation(pitch=0, yaw=-0, roll=0))
            }
        ),
        "road_intersection_5": IntersectionConfig(
            carla.Transform(carla.Location(x=237, y=-508, z=46.74), carla.Rotation(pitch=0, yaw=90, roll=0)),
            {
                "back_camera": carla.Transform(carla.Location(x=237, y=-515, z=49.38),
                                               carla.Rotation(pitch=0, yaw=-90, roll=0)),
                "front_camera": carla.Transform(carla.Location(x=237, y=-501, z=49.38),
                                                carla.Rotation(pitch=0, yaw=90, roll=0)),
                "right_camera": carla.Transform(carla.Location(x=233, y=-515, z=49.37),
                                                carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "front_right_camera": carla.Transform(carla.Location(x=233, y=-501, z=49.39),
                                                      carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "left_camera": carla.Transform(carla.Location(x=241, y=-515, z=49.42),
                                               carla.Rotation(pitch=0, yaw=-0, roll=0)),
                "front_left_camera": carla.Transform(carla.Location(x=241, y=-501, z=49.37),
                                                     carla.Rotation(pitch=0, yaw=-0, roll=0))
            }
        )
    },
    "Town05": {
        "road_intersection_1": IntersectionConfig(
            carla.Transform(carla.Location(x=126, y=30, z=0.98),
                            carla.Rotation(pitch=0, yaw=90, roll=0)),
            {
                "back_camera": carla.Transform(carla.Location(x=126, y=23, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-90, roll=0)),
                "front_camera": carla.Transform(carla.Location(x=126, y=37, z=3.6),
                                                carla.Rotation(pitch=0, yaw=90, roll=0)),
                "right_camera": carla.Transform(carla.Location(x=122, y=23, z=3.6),
                                                carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "front_right_camera": carla.Transform(carla.Location(x=122, y=37, z=3.6),
                                                      carla.Rotation(pitch=0, yaw=-178, roll=0)),
                "left_camera": carla.Transform(carla.Location(x=130, y=23, z=3.6),
                                               carla.Rotation(pitch=0, yaw=-0, roll=0)),
                "front_left_camera": carla.Transform(carla.Location(x=130, y=37, z=3.6),
                                                     carla.Rotation(pitch=0, yaw=-0, roll=0))
            }
        )
    }
}