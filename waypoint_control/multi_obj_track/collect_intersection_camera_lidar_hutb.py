"""
     模拟有ego_vehicle的情况：
     1.ego_vehicle没有实体，但是ego_vehicle_transform 与雷达的一致，仅z坐标不同
     2.修改camera_loc 和 lidar_loc 设置在路口中间，先试验理想状态下的轨迹跟踪
     3.保存数据格式为 panda_set 的格式
         camera_folder
         .mat
         .gpsData.mat 自车经纬等信息（可以省去，需要修改helperGenerateEgoTrajectory.m）

     ego_vehicle coordinate  x：前，y：左侧 z:向上
     4.多目标融合检测的实际范围是在45m以内

"""
import math
import time
import numpy as np
import carla
import os
import cv2
import random
import scipy.io
import argparse
import json
import subprocess
import pickle
import struct
import itertools
import torch
import torchvision.models as models
import torchvision.transforms as transforms
import joblib
import multiprocessing
import traceback
import queue
import shutil

from PIL import Image
from fontTools.merge.util import current_time
from ultralytics import YOLO
from queue import Queue
from queue import Empty
from scipy.spatial.transform import Rotation as R
from config import IntersectionConfig, town_configurations, get_junction_config
DATA_MUN = 500
DROP_BUFFER_TIME = 50   # 车辆落地前的缓冲时间，防止车辆还没落地就开始保存图片
PEDESTRIAN_STEER_INTERVAL = 10  # 每 10 帧沿人行道纠偏一次，20 Hz 下约 2 Hz
FUSION_DETECTION_ACTUAL_DIS = 51.2  # 多目标跟踪的实际检测距离

# 车辆固定路线：生成点在路口入口前多远（沿驶入车道），同一入口错开生成多辆。
VEHICLE_SPAWN_OFFSETS = (8.0, 20.0, 30.0)
# 两个行人生成点小于该距离视为同一点，避免同时生成时碰撞失败。
PEDESTRIAN_SPAWN_MIN_DIST = 2.0
WAITE_NEXT_INTERSECTION_TIME = 300  # 等待一定时间后第二路口相机雷达开始记录数据

# 训练集雷达离路面约 0.8 m；个别路口的虚拟 ego 站在高台上，目标在雷达系里整体偏低
# （junc2 真值中心 z 中位数约 -2.1 m），会掉出 pv_rcnn 的训练分布，置信度被压低。
# 推理前把送检点云的整体 z 抬高，读回检测框时再减回去；原始点云/标签和世界坐标不受影响。
Z_OFFSET_BY_JUNC = {
    2: 2.6,   # 11 帧实测：Car 4.5→5.9/6，Pedestrian 1.1→6.9/10（阈值 0.6）
}


def get_z_offset(junc):
    """按路口号返回推理前的点云 z 抬高量（m），未知路口返回 0。"""
    s = str(junc)
    tail = s.split('junc')[-1] if 'junc' in s else s.rsplit('_', 1)[-1]
    if tail.isdigit():
        return float(Z_OFFSET_BY_JUNC.get(int(tail), 0.0))
    return 0.0


config_path = "sensor_config.json"
# 定义全局变量
global_time = 0.0
base_frame = None
# openpcdet进行目标识别所用时间
extra_time = 0
# yolo子进程所用时间
yolo_time = 0

relativePose_to_egoVehicle = {
       "back_camera": [-7.00, 0.00, 2.62, -180.00, 0.00, 0.00],    # 1
       "front_camera": [7.00, 0.00, 2.62, 0.00, 0.00, 0.00],       # 2
       "right_camera": [0.00, -4.00, 2.62, -90.00, 0.00, 0.00],    # 6
       "front_right_camera": [7.00, -4.00, 2.62, -90.00, 0.00, 0.00],   # 4
       "left_camera": [0.00, 4.00, 2.62, 90.00, 0.00, 0.00],            # 5
       "front_left_camera": [7.00, 4.00, 2.62, 90.00, 0.00, 0.00]   # 3
}
relativePose_lidar_to_egoVehicle = [0, 0, 0.82, 0, 0, 0, 0, 0, 0]

# 相机名称列表
camera_names = [
    'back_camera', 'front_camera', 'front_left_camera',
    'front_right_camera', 'left_camera', 'right_camera'
]

class SimpleBoxes:
    def __init__(self, boxes_dict):
        self.xyxy = boxes_dict['xyxy']
        self.xywh = boxes_dict['xywh']
        self.xywhn = boxes_dict['xywhn']
        self.conf = boxes_dict['conf']
        self.cls = boxes_dict['cls']
        self.id = boxes_dict['id']

    def __len__(self):
        return len(self.conf) if self.conf is not None else 0

class SimpleResults:
    def __init__(self, data_dict):
        self.orig_img = data_dict['orig_img']
        self.orig_shape = data_dict['orig_shape']
        self.names = data_dict['names']
        self._plot_img = data_dict.get('plot_img')
        self.boxes = SimpleBoxes(data_dict['boxes']) if data_dict['boxes'] else None

    def plot(self):
        if self._plot_img is not None:
            return self._plot_img
        raise RuntimeError("plot_img not available. Set plot=True in worker.")


def extract_results_data(results):
    """将 ultralytics Results 转换为字典列表（不传输 orig_img 以提升跨进程性能）"""
    data_list = []
    for r in results:
        item = {
            "orig_img": None,  # 占位，留给主进程在本地挂载，防止 KeyError
            "orig_shape": getattr(r, "orig_shape", None),  # (h, w)
            "path": getattr(r, "path", None),
            "speed": getattr(r, "speed", {}),
            "names": getattr(r, "names", {}),
        }

        # 提取检测框
        if hasattr(r, "boxes") and r.boxes is not None and len(r.boxes) > 0:
            boxes = r.boxes
            item["boxes"] = {
                "xyxy": (
                    boxes.xyxy.cpu().numpy() if boxes.xyxy is not None else None
                ),
                "xywh": (
                    boxes.xywh.cpu().numpy() if boxes.xywh is not None else None
                ),
                "xywhn": (
                    boxes.xywhn.cpu().numpy()
                    if boxes.xywhn is not None
                    else None
                ),
                "conf": (
                    boxes.conf.cpu().numpy() if boxes.conf is not None else None
                ),
                "cls": (
                    boxes.cls.cpu().numpy().astype(int)
                    if boxes.cls is not None
                    else None
                ),
                "id": (
                    boxes.id.cpu().numpy() if boxes.id is not None else None
                ),
            }
        else:
            item["boxes"] = None

        data_list.append(item)

    return data_list


def yolo_worker(input_q, output_q):
    os.environ.pop('LD_PRELOAD', None)
    try:
        model = YOLO('yolov8n.pt')
    except Exception as e:
        # 加载失败时回传错误消息，防止主进程死等
        output_q.put((-1, f"INIT_ERROR: {e}"))
        return

    while True:
        task = input_q.get()
        if task is None:
            break

        img_id, img = task
        try:
            results = model.predict(img, conf=0.25, iou=0.7, verbose=False)
            data = extract_results_data(results)
            output_q.put((img_id, data))  # 成功传回数据
        except Exception as e:
            # 捕获推理中的所有报错，主动往队列塞一个 Error 标识
            print(f"【子进程】处理帧 {img_id} 时报错: {e}")
            output_q.put((img_id, f"WORKER_ERROR: {e}"))

def create_town_folder(town):
    folder_name = f"{town}"
    # 检查文件夹是否已存在，若不存在则创建
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)
        print(f"Created folder: {folder_name}")
    return folder_name


# 创建保存雷达数据的文件夹
def create_radar_folder(junc, town_folder):
    folder_name = f"{town_folder}/{junc}"
    # 检查文件夹是否已存在，若不存在则创建
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)
        print(f"Created folder: {folder_name}")
    return folder_name

# 创建保存相机数据的文件夹
def create_camera_folder(camera_id, junc, town_folder):
    folder_name = f"{town_folder}/{junc}/camera/{camera_id}"
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)
        print(f"Created folder: {folder_name}")
    return folder_name


def rename_intersection(input_string):
    # 检查输入字符串是否以 'road_intersection_' 开头
    if input_string.startswith('road_intersection_'):
        # 提取数字部分
        num_str = input_string.split('_')[-1]  # 分割字符串并取最后一个部分（假设数字总是在最后）
        # 构建新的字符串
        new_string = f'test_data_junc{num_str}'
        return new_string
    else:
        # 如果输入字符串不符合预期格式，可以返回原字符串或抛出异常
        return input_string  # 这里简单返回原字符串，但实际应用中可能需要更复杂的错误处理


# 保存车辆标签
def save_point_label(world, location, lidar_to_world_inv, time_stamp, all_vehicle_labels, all_pedestrian_labels):
    # 获取雷达检测范围内的全部车辆
    # 获取附近的所有车辆
    vehicle_list = world.get_actors().filter("*vehicle*")
    pedestrian_list = world.get_actors().filter("*walker*")

    # 筛选出距离雷达小于 45 米的车辆
    # def dist(v):
    #     return v.get_location().distance(location)
    def dist(actor):
        return actor.get_location().distance(location)
    # 筛选出距离小于 LIDAR_RANGE 的车辆
    # vehicle_list = list(filter(lambda v: dist(v) < FUSION_DETECTION_ACTUAL_DIS, vehicle_list))
    vehicle_list = list(filter(lambda actor: dist(actor) < FUSION_DETECTION_ACTUAL_DIS, vehicle_list))
    pedestrian_list = list(filter(lambda actor: dist(actor) < FUSION_DETECTION_ACTUAL_DIS, pedestrian_list))
    vehicle_labels = []  # 车辆标签列表
    pedestrian_labels = []  # 行人标签列表
    car_labels = []  # Car 标签列表
    truck_labels = []  # Truck 标签列表
    pedestrian_labelspy = []  # Pedestrian 标签列表
    # 获取标签NX9
    for vehicle in vehicle_list:
        bounding_box = vehicle.bounding_box
        bbox_z = bounding_box.location.z
        location = vehicle.get_transform().location
        rotation = vehicle.get_transform().rotation
        bounding_box_location = np.array([location.x, location.y, location.z + bbox_z, 1])
        # 使用逆变换矩阵将位置从世界坐标系转换到雷达坐标系
        bounding_box_location_lidar = lidar_to_world_inv @ bounding_box_location  # 矩阵乘法
        bounding_box_location_lidar = bounding_box_location_lidar[:3]  # 去掉齐次坐标部分，得到三维坐标

        # 获取边界框的宽长高
        bounding_box_extent = bounding_box.extent
        length = 2 * bounding_box_extent.x
        width = 2 * bounding_box_extent.y
        height = 2 * bounding_box_extent.z

        bounding_box_rotation = np.array([rotation.yaw, rotation.pitch, rotation.roll])
        # 将 Euler 角（pitch, yaw, roll）转换为旋转矩阵（3x3）
        rotation_matrix_world = R.from_euler('zyx', bounding_box_rotation, degrees=True).as_matrix()
        # 使用逆变换矩阵将位置从世界坐标系转换到雷达坐标系
        rotation_matrix_lidar = lidar_to_world_inv[:3, :3] @ rotation_matrix_world
        rotation_lidar = R.from_matrix(rotation_matrix_lidar)
        euler_angles_lidar = rotation_lidar.as_euler('zyx', degrees=True)
        # 输出转换后的 pitch, yaw, roll
        yaw_degrees, pitch_lidar, roll_lidar = euler_angles_lidar

        # 将角度转换为弧度
        # 此时范围会变成大约 [-3.14, 3.14]，即 [-π, π]
        yaw_radians = yaw_degrees * (np.pi / 180.0)
        # 将 [-π, π] 映射到 [0, 2π]
        yaw_lidar = yaw_radians % (2 * np.pi)

        # 构造标签数据（Nx9 格式）
        label = [
            bounding_box_location_lidar[0],  # x
            bounding_box_location_lidar[1],  # y
            bounding_box_location_lidar[2] + 0.3,
            length,
            width,
            height
            # pitch_lidar,  # pitch
            # roll_lidar,  # roll
            # yaw_lidar  # yaw
        ]

        # 判断车辆的类别（Car, Truck）
        category = recognize_vehicle_class(vehicle)

        labelpy = [
            bounding_box_location_lidar[0],  # x
            bounding_box_location_lidar[1],  # y
            bounding_box_location_lidar[2] + 0.3,  # z ,需要把z替换成bounding_box.z
            length,
            width,
            height,
            yaw_lidar,  # yaw
            category
        ]
        # 根据类别保存标签
        if category == "Car":
            car_labels.append(labelpy)
        elif category == "Truck":
            truck_labels.append(labelpy)

        vehicle_id = vehicle.id
        vehicle_labels.append((time_stamp, vehicle_id, label))
    if not vehicle_list:
        vehicle_labels.append((time_stamp, None, None))
        # raise RuntimeError(f"时间戳 {time_stamp} 处未检测到任何车辆，数据可能不完整。")
    all_vehicle_labels.append(vehicle_labels)


    # 获取行人标签
    step = 2  # 每隔1个元素遍历（步长为2）
    for pedestrian in pedestrian_list[1::step]:
        # for pedestrian in pedestrian_list:
        bounding_box = pedestrian.bounding_box
        bbox_z = bounding_box.location.z
        location = pedestrian.get_transform().location
        rotation = pedestrian.get_transform().rotation
        bounding_box_location = np.array([location.x, location.y, location.z + bbox_z, 1])
        # 使用逆变换矩阵将位置从世界坐标系转换到雷达坐标系
        bounding_box_location_lidar = lidar_to_world_inv @ bounding_box_location  # 矩阵乘法
        bounding_box_location_lidar = bounding_box_location_lidar[:3]  # 去掉齐次坐标部分，得到三维坐标

        # 获取边界框的宽长高
        bounding_box_extent = bounding_box.extent
        length = 2 * bounding_box_extent.x
        width = 2 * bounding_box_extent.y
        height = 2 * bounding_box_extent.z

        bounding_box_rotation = np.array([rotation.yaw, rotation.pitch, rotation.roll])
        # 将 Euler 角（pitch, yaw, roll）转换为旋转矩阵（3x3）
        rotation_matrix_world = R.from_euler('zyx', bounding_box_rotation, degrees=True).as_matrix()
        # 使用逆变换矩阵将位置从世界坐标系转换到雷达坐标系
        rotation_matrix_lidar = lidar_to_world_inv[:3, :3] @ rotation_matrix_world
        rotation_lidar = R.from_matrix(rotation_matrix_lidar)
        euler_angles_lidar = rotation_lidar.as_euler('zyx', degrees=True)
        # 输出转换后的 pitch, yaw, roll
        yaw_degrees, pitch_lidar, roll_lidar = euler_angles_lidar
        # 将角度转换为弧度
        # 此时范围会变成大约 [-3.14, 3.14]，即 [-π, π]
        yaw_radians = yaw_degrees * (np.pi / 180.0)
        # 将 [-π, π] 映射到 [0, 2π]
        yaw_lidar = yaw_radians % (2 * np.pi)

        # 构造标签数据（Nx9 格式）
        label = [
            bounding_box_location_lidar[0],  # x
            bounding_box_location_lidar[1],  # y
            bounding_box_location_lidar[2] + height / 2,  # z ,需要把z替换成bounding_box.z
            length,
            width,
            height,
            # pitch_lidar,  # pitch
            # roll_lidar,  # roll
            # yaw_lidar  # yaw
        ]

        # 构造标签数据（Nx9 格式）
        labelpy = [
            bounding_box_location_lidar[0],  # x
            bounding_box_location_lidar[1],  # y
            bounding_box_location_lidar[2] + height / 2,  # z ,需要把z替换成bounding_box.z
            length,
            width,
            height,
            yaw_lidar,  # yaw
            'Pedestrian'
        ]
        pedestrian_labelspy.append(labelpy)  # 行人标签直接保存，无需分类

        pedestrian_id = pedestrian.id
        pedestrian_labels.append((time_stamp, pedestrian_id, label))
    if not pedestrian_list:
        pedestrian_labels.append((time_stamp, None, None))
        # raise RuntimeError(f"时间戳 {time_stamp} 处未检测到任何行人，数据可能不完整。")
    all_pedestrian_labels.append(pedestrian_labels)

    # 将所有类别的标签合并到一个列表中
    all_labels = []

    # 处理Car标签
    if len(car_labels) > 0:
        for label in car_labels:
            if len(label) >= 7:
                # 格式化数值为两位小数
                formatted_label = []
                for i, value in enumerate(label):
                    if i < 7:  # 前7个是数值
                        formatted_label.append(f"{float(value):.2f}")  # 格式化为两位小数
                    else:  # 第8个及以后是类别名称
                        formatted_label.append(str(value))

                # 如果只有7个字段，添加类别名
                if len(formatted_label) == 7:
                    formatted_label.append("Vehicle")

                all_labels.append(formatted_label)

    # 处理Truck标签
    if len(truck_labels) > 0:
        for label in truck_labels:
            if len(label) >= 7:
                formatted_label = []
                for i, value in enumerate(label):
                    if i < 7:
                        formatted_label.append(f"{float(value):.2f}")
                    else:
                        formatted_label.append(str(value))

                if len(formatted_label) == 7:
                    formatted_label.append("Truck")

                all_labels.append(formatted_label)

    # 处理Pedestrian标签
    if len(pedestrian_labelspy) > 0:
        for label in pedestrian_labelspy:
            if len(label) >= 7:
                formatted_label = []
                for i, value in enumerate(label):
                    if i < 7:
                        formatted_label.append(f"{float(value):.2f}")
                    else:
                        formatted_label.append(str(value))

                if len(formatted_label) == 7:
                    formatted_label.append("Pedestrian")

                all_labels.append(formatted_label)

    return all_labels


def send_v2x_message_lidar(lidar_data, sensor, pkl_file_path, junc, world):
    try:
        # 1. 读取 pkl 文件获取帧 ID
        with open(pkl_file_path, 'rb') as f:
            data = pickle.load(f)
        if isinstance(data, list):
            data = data[0]
        # 送检点云抬高过，检测框 z 要减回去，保证发送的是原始雷达坐标系
        z_offset = get_z_offset(junc)
        if z_offset and isinstance(data, dict) and data.get('boxes_lidar') is not None:
            boxes_lidar = np.asarray(data['boxes_lidar'])
            if boxes_lidar.size:
                boxes_lidar[:, 2] -= z_offset
                data['boxes_lidar'] = boxes_lidar
        # 获取 frame_id 并转为字符串 (如果没有则默认为 "0")
        frame_id = str(data.get('frame_id', '0'))

        # # 获取当前时间戳 (保留4位小数即可)
        # current_time = f"{time.time() - extra_time:.4f}"

        send_lidar_message(data, sensor, world, junc)
        # 拼接成最简单的纯文本字符串，用逗号隔开
        # text_payload = f"{frame_id},{current_time},{junc},点云数据"
        # msg = carla.CustomV2XBytes()
        # msg.set_bytes(bytearray(text_payload, 'utf-8'))
        # sensor.send(msg)

    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[发包报错]: {e}")

def send_lidar_message(data, sensor, world, junc):
    # 将核心数据提取出来
    boxes_lidar = data['boxes_lidar']
    scores = data['score']
    frame_id = data['frame_id']
    junc = junc.split('_')[-1]

    for i in range(len(boxes_lidar)):
        # 提取第 i 行的框和得分
        box = boxes_lidar[i]
        obj_score = scores[i]
        # 将框解包
        x, y, z, l, w, h, yaw = box
        x = format_8_chars(x)
        y = format_8_chars(y)
        z = format_8_chars(z)
        l = format_8_chars(l)
        w = format_8_chars(w)
        h = format_8_chars(h)
        yaw = format_8_chars(yaw)
        # 当得分大于0.6时，视为有效数据并发送
        if obj_score > 0.6:
            # 获取当前时间戳 (保留4位小数即可)
            current_time = f"{time.time() - extra_time:.4f}"
            # 拼接成最简单的纯文本字符串，用逗号隔开
            text_payload = f"{frame_id},{junc},{x},{y},{z},{l},{w},{h},{yaw},{current_time},ptd"
            msg = carla.CustomV2XBytes()
            msg.set_bytes(bytearray(text_payload, 'utf-8'))
            sensor.send(msg)


def format_8_chars(val):
    """强制将数字格式化为刚好 8 位的字符串：超长截断，不够右边补0"""
    s = str(val)
    # 如果是纯整数（比如 15），给它加个小数点变成 "15."，方便后面补0
    if '.' not in s:
        s += '.'
    # 如果长度超过 8，直接强行截断
    if len(s) > 8:
        return s[:8]
    # 如果长度不够 8，使用 ljust 在右侧补 '0'
    else:
        return s.ljust(8, '0')

# 定义函数来保存雷达点云数据
def save_radar_data(radar_data, world, ego_vehicle_transform, actual_vehicle_num, actual_pedestrian_num,lidar_to_world_inv, all_vehicle_labels, all_pedestrian_labels, junc, town_folder, file_num, sensors, num):
    global global_time
    # 获取当前帧编号
    current_frame = radar_data.frame
    # 时间戳
    # timestamp = world.get_snapshot().timestamp.elapsed_seconds
    timestamp = global_time
    global_time = timestamp + 0.05
    location = ego_vehicle_transform.location
    all_labels = save_point_label(world, location, lidar_to_world_inv, timestamp, all_vehicle_labels, all_pedestrian_labels)

    # 获取雷达数据并将其转化为numpy数组
    points = np.frombuffer(radar_data.raw_data, dtype=np.dtype('f4'))
    points = np.reshape(points, (len(points) // 4, 4))
    location = points[:, :3]
    # 将 location 转换为 float64（即 double 类型）
    location = location.astype(np.float64)
    intensity = points[:, 3].reshape(-1, 1).astype(np.float64)  # 获取强度数据（第四通道）
    # intensity_scaled = np.round(intensity * 255).astype(np.uint8)
    count = location.shape[0]
    # 计算 x 的范围
    x_limits = [np.min(location[:, 0]), np.max(location[:, 0])]  # x 轴的最小值和最大值
    y_limits = [np.min(location[:, 1]), np.max(location[:, 1])]  # y 轴的最小值和最大值
    z_limits = [np.min(location[:, 2]), np.max(location[:, 2])]  # z 轴的最小值和最大值

    # 创建存储数据的文件夹
    radar_folder = create_radar_folder(junc, town_folder)
    file_name = os.path.join(radar_folder, f"{current_frame}.mat")
    LidarData = {
        'PointCloud': {
            'Location': location,
            'Count': count,
            'XLimits': x_limits,
            'YLimits': y_limits,
            'ZLimits': z_limits,
            'Color': [],
            'Normal': [],
            'Intensity': intensity
        },
        'Timestamp': timestamp,
        'Pose': {
            'Position': relativePose_lidar_to_egoVehicle[:3],
            'Velocity': [0, 0, 0],
            'Orientation': [0, 0, 0]
        },
        'Detections': []
    }

    # 创建CameraData结构体
    camera_data = []
    for i, name in enumerate(camera_names):
        camera_data.append({
            'ImagePath': f"camera/{name}/{current_frame}.jpg",  # 字符串路径
            'Pose': {
                'Position': relativePose_to_egoVehicle[name][:3],  # 单独的struct
                'Velocity': [0, 0, 0],  # 静止速度
                'Orientation': relativePose_to_egoVehicle[name][3:]  # 姿态
            },
            'Timestamp': timestamp,  # 时间戳
            'Detections': []  # 假设是检测框数据
        })

    # 构造 MATLAB 的结构体数组
    # 逐字段提取，确保 MATLAB 能正确识别为 struct array
    CameraData = np.zeros(len(camera_data), dtype=[
        ('ImagePath', 'O'),
        ('Pose', 'O'),
        ('Timestamp', 'float64'),
        ('Detections', 'O')
    ])

    for i, entry in enumerate(camera_data):
        CameraData[i] = (
            entry['ImagePath'],  # 字符串路径
            entry['Pose'],  # Pose 字典会被转换为 MATLAB 的 struct
            entry['Timestamp'],  # 时间戳
            entry['Detections']  # 5x4 矩阵
        )
    datalog = {
        'LidarData': LidarData,
        'CameraData': CameraData  # 使用结构体数组
    }
    vehicle_list = []
    pedestrian_list = []
    # 保存每一帧融合检测实际范围内的车辆和行人数量
    vehicle_list = world.get_actors().filter("*vehicle*")
    pedestrian_list = world.get_actors().filter("*walker*")

    # def dist(v):
    #     return v.get_location().distance(ego_vehicle_transform.location)
    def dist(actor):
        return actor.get_location().distance(ego_vehicle_transform.location)

    vehicle_list = [actor for actor in vehicle_list if dist(actor) < FUSION_DETECTION_ACTUAL_DIS]
    pedestrian_list = [actor for actor in pedestrian_list if dist(actor) < FUSION_DETECTION_ACTUAL_DIS]
    vehicle_count = len(vehicle_list)
    pedestrian_count = len(pedestrian_list)
    actual_vehicle_num.append((timestamp, vehicle_count))
    actual_pedestrian_num.append((timestamp, pedestrian_count))


    # 将点云数据保存为 .mat 文件
    # 使用 scipy.io.savemat 保存数据，MATLAB 可以读取的格式
    scipy.io.savemat(file_name, {'datalog': datalog})


    # 提取 points 的前四列
    locationpy = points[:, :4]
    # 将 locationpy 转换为 float64（即 double 类型）
    locationpy = locationpy.astype(np.float32)
    # 如果 timestamp 是单个值，创建重复的数组
    # if np.isscalar(timestamp):
    #     timestamp_array = np.full((locationpy.shape[0], 1), timestamp, dtype=np.float32)
    # else:
    #     # 如果 timestamp 已经是数组，确保形状正确
    #     timestamp_array = timestamp.reshape(-1, 1)

    # 水平拼接 location 前四列和 timestamp
    # datalogpy = np.column_stack([locationpy, timestamp_array])

    datalogpy = locationpy

    # 1. 直接保存 datalogpy 为 .npy
    radar_folder = create_radar_folder_py(town_folder, junc)
    np.save(os.path.join(radar_folder, f"{file_num}.npy"), datalogpy)
    # 保存备份用于目标检测
    target_dir = "/home/yons/traffic_twin/waypoint_control/multi_obj_track/OpenPCDet/data/custom/points"
    clear_folder_contents(target_dir)
    # 送检副本按路口做 z 归一化；train_data 里的原始点云保持不动
    z_offset = get_z_offset(junc)
    infer_points = datalogpy
    if z_offset:
        infer_points = datalogpy.copy()
        infer_points[:, 2] += z_offset
    np.save(os.path.join(target_dir, f"{file_num}.npy"), infer_points)
    # 2. 保存 label 为 .txt
    label_folder = create_label_folder(town_folder, junc)
    with open(os.path.join(label_folder, f"{file_num}.txt"), 'w') as f:
        # 处理不同的数据结构
        if isinstance(all_labels, list):
            # 检查是否是嵌套列表（多个标签）
            if all_labels and isinstance(all_labels[0], list):
                # 多个标签：每行一个标签
                for label_item in all_labels:
                    line = " ".join(str(item) for item in label_item)
                    f.write(line + "\n")
            else:
                # 单个标签：一行
                line = " ".join(str(item) for item in all_labels)
                f.write(line + "\n")
        else:
            # 其他类型（字符串、数字等）
            f.write(str(all_labels))

    # 保存备份用于目标检测
    goal_dir = "/home/yons/traffic_twin/waypoint_control/multi_obj_track/OpenPCDet/data/custom/labels"
    clear_folder_contents(goal_dir)
    with open(os.path.join(goal_dir, f"{file_num}.txt"), 'w') as f:
        # 处理不同的数据结构
        if isinstance(all_labels, list):
            # 检查是否是嵌套列表（多个标签）
            if all_labels and isinstance(all_labels[0], list):
                # 多个标签：每行一个标签
                for label_item in all_labels:
                    line = " ".join(str(item) for item in label_item)
                    f.write(line + "\n")
            else:
                # 单个标签：一行
                line = " ".join(str(item) for item in all_labels)
                f.write(line + "\n")
        else:
            # 其他类型（字符串、数字等）
            f.write(str(all_labels))
    # 3. 每次保存 file_num 到 num.txt，并换行
    with open("num.txt", 'a') as f:  # 'a' 表示追加模式
        f.write(str(file_num) + "\n")  # 添加换行符
    # 保存备份用于目标检测
    dir_train = "/home/yons/traffic_twin/waypoint_control/multi_obj_track/OpenPCDet/data/custom/ImageSets/train.txt"
    dir_val = "/home/yons/traffic_twin/waypoint_control/multi_obj_track/OpenPCDet/data/custom/ImageSets/val.txt"
    with open(dir_train, 'w') as f:
        f.write(str(file_num) + "\n")  # 添加换行符
    with open(dir_val, 'w') as f:
        f.write(str(file_num) + "\n")  # 添加换行符

    # 运行自动化目标检测脚本
    duration = run_shell_script()
    global extra_time
    extra_time += duration

    sensor = sensors["v2x_point"]
    pkl_file_path = "/home/yons/traffic_twin/waypoint_control/multi_obj_track/OpenPCDet/output/cfgs/custom_models/pv_rcnn/default/pv_rcnn/default/pv_rcnn/default/eval/epoch_no_number/val/default/result.pkl"
    send_v2x_message_lidar(radar_data, sensor, pkl_file_path, junc, world)

# 更新目标检测的文件夹
def clear_folder_contents(folder_path):
    # 如果文件夹本来就不存在，直接建一个就行了
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"文件夹不存在，已新建: {folder_path}")
        return

    # 如果存在，就遍历里面的所有内容
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        try:
            # 如果是普通文件或软链接，直接删除
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)  # 等同于 os.remove
            # 如果里面还有子文件夹，用 shutil.rmtree 删掉子文件夹
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
        except Exception as e:
            print(f'删除 {file_path} 失败。原因: {e}')

    print(f"文件夹内容已清空: {folder_path}")

# 定义函数来保存相机图像数据
def save_camera_data(image_data, camera_id, junc, town_folder, model, sensors, num, pca_model, quantize_scale, resnet_model, img_preprocess, compute_device, input_queue, output_queue, p):
    global base_frame
    current_frame = image_data.frame
    # 如果是第一帧，就把它的 ID 存为基数
    if base_frame is None:
        base_frame = current_frame
        print(f"收到第一帧数据！将原始帧 ID {base_frame} 设置为基数 0。")
    # 计算重置后的当前帧
    normalized_frame = current_frame - base_frame
    frame_str = f"{normalized_frame:06d}"

    image = np.array(image_data.raw_data)
    image = image.reshape((image_data.height, image_data.width, 4))  # 4th channel is alpha
    image = image[:, :, :3]  # 去掉 alpha 通道，只保留 RGB
    # 记录额外时间

    # 使用yolov8检测图片
    # 设置为 spawn 启动模式
    # multiprocessing.set_start_method("spawn", force=True)
    #
    # input_queue = multiprocessing.Queue()
    # output_queue = multiprocessing.Queue()
    #
    # p = multiprocessing.Process(
    #     target=yolo_worker, args=(input_queue, output_queue)
    # )
    # p.start()

    # 发送给 YOLO 子进程
    input_queue.put((1, image))

    # 安全获取结果
    try:
        # 设置 3 秒超时，防止死锁
        img_id, yolo_data = output_queue.get(timeout=3.0)

        # 检查返回的是否是子进程发送的报错字符串
        if isinstance(yolo_data, str) and "ERROR" in yolo_data:
            print(f"主进程捕获到子进程报错，跳过当前帧: {yolo_data}")
        else:
            # 重新挂载图片
            for item in yolo_data:
                item['orig_img'] = image
            print("成功获得结果！")

    except queue.Empty:
        # 如果超时了，检查子进程是否还活着
        if not p.is_alive():
            print("【严重错误】YOLO 子进程已经崩溃死亡！退出循环或重新启动子进程。")
            p.terminate()  # 强行释放资源
        else:
            print("【警告】YOLO 处理超时，但子进程仍存活，跳过此帧。")

    # 结束进程
    # input_queue.put(None)
    # p.join()

    # 将字典包装为 SimpleResults 对象
    results = [SimpleResults(d) for d in yolo_data]
    # results = model.predict(source=image)
    result = results[0]


    if camera_id == "back_camera":
        sensor = sensors["v2x_back"]
    elif camera_id == "front_camera":
        sensor = sensors["v2x_front"]
    elif camera_id == "right_camera":
        sensor = sensors["v2x_front_left"]
    elif camera_id == "front_right_camera":
        sensor = sensors["v2x_front_right"]
    elif camera_id == "left_camera":
        sensor = sensors["v2x_left"]
    elif camera_id == "front_left_camera":
        sensor = sensors["v2x_right"]

    send_v2x_message_camera(sensor, junc, frame_str, result, camera_id, pca_model, quantize_scale, image, resnet_model, img_preprocess, compute_device)

    camera_folder = create_camera_folder(camera_id, junc, town_folder)
    file_name = os.path.join(camera_folder, f"{current_frame}.jpg")
    try:
        cv2.imwrite(file_name, image)  # 使用 OpenCV 保存图像
    except Exception as e:
        print(f"Error saving image for frame {current_frame}: {e}")
        return None
    return image


def send_v2x_message_camera(sensor, junc, frame_id, result, camera_id, pca_model, quantize_scale, image=None,
                            model=None, preprocess=None, device=None):
    try:
        # 简化路口编号
        junc = junc.split('_')[-1]
        # 目标类别名称
        target_classes = ['person', 'car', 'truck', 'bus']
        boxes = result.boxes

        # 判空检查：如果 boxes 为 None 或长度为 0，直接 return（无目标不发包）
        if boxes is None or len(boxes) == 0:
            return

        orig_img = result.orig_img if hasattr(result, 'orig_img') else image

        number = 0

        # 遍历图片中的每一个检测框
        for i in range(len(boxes)):
            # 提取置信度
            conf = float(boxes.conf[i].item())

            # 置信度大于 0.25
            if conf > 0.25:
                # 提取类别 ID 并翻译成名称
                cls_id = int(boxes.cls[i].item())
                class_name = result.names[cls_id]

                # 只保留人和车
                if class_name in target_classes:
                    number = number + 1
                    current_time = f"{time.time() - extra_time:.4f}"
                    # 提取中心点和宽高
                    coords = boxes.xywh[i].tolist()
                    x, y, w, h =  coords
                    if orig_img is not None and model is not None:
                        xyxy = boxes.xyxy[i].tolist()
                        x1, y1, x2, y2 = [int(val) for val in xyxy]

                        # 边界保护
                        img_h, img_w = orig_img.shape[:2]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(img_w, x2), min(img_h, y2)

                        # 切片裁剪
                        cropped_image = orig_img[y1:y2, x1:x2]

                        # 检查裁剪后的图像是否有效
                        if cropped_image.size > 0:
                            # 调用独立的函数提取特征
                            feature_vector = extract_feature(
                                cropped_image,
                                model,
                                preprocess,
                                device
                            )
                            # 压缩特征值
                            feature_bytes = compress_feature_to_24bytes(feature_vector, pca_model, quantize_scale)
                            frameid = int(frame_id)
                            # junc_id = int(junc[4:])

                            text_payload = struct.pack('<i 5s 20s i 24s', frameid, junc.encode('utf-8'), camera_id.encode('utf-8'), number, feature_bytes)
                            msg = carla.CustomV2XBytes()
                            msg.set_bytes(bytearray(text_payload))
                            sensor.send(msg)

                    x = format_8_chars(x)
                    y = format_8_chars(y)
                    w = format_8_chars(w)
                    h = format_8_chars(h)

                    # 统一把各种车叫做 "vehicle"，人叫 "person"
                    final_type = "person" if class_name == "person" else "vehicle"

                    text_payload = f"{frame_id},{junc},{camera_id},{final_type},{current_time},{x},{y},{w},{h},{number},img"
                    msg = carla.CustomV2XBytes()
                    msg.set_bytes(bytearray(text_payload, 'utf-8'))
                    sensor.send(msg)

    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f" [发包报错]: {e}")


def compress_feature_to_24bytes(feature_2048, pca, scale):
    """
    将 2048 维特征压缩为 24 字节的二进制流
    """
    # PCA 降维
    feature_24d = pca.transform(feature_2048.reshape(1, -1))[0]
    # INT8 量化
    quantized_feature = np.clip(np.round(feature_24d * scale), -128, 127).astype(np.int8)
    # 转为纯二进制字节流
    return quantized_feature.tobytes()


def extract_feature(cropped_image_bgr, model, preprocess, device):
    """
    提取裁剪图像的特征向量
    """
    if cropped_image_bgr.size == 0:
        return None

    # BGR 转 RGB
    img_rgb = cv2.cvtColor(cropped_image_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)

    # 预处理并增加 Batch 维度: (1, C, H, W)
    input_tensor = preprocess(img_pil).unsqueeze(0).to(device)

    # 提取特征
    with torch.no_grad():
        feature = model(input_tensor)

    # 展平为 1D 数组 (长度为 2048)
    return feature.squeeze().cpu().numpy()

def sensor_callback(sensor_data, sensor_queue, sensor_name):
    sensor_queue.put((sensor_data, sensor_name))

# 记录雷达和相机数据
def setup_sensors(world, addtion_param, sensor_queue, transform, camera_loc):
    lidar = None
    camera_dict = {}
    # 配置LiDAR传感器
    lidar_bp = world.get_blueprint_library().find('sensor.lidar.ray_cast')
    lidar_bp.set_attribute('dropoff_general_rate', '0.1')
    lidar_bp.set_attribute('dropoff_intensity_limit',
                           lidar_bp.get_attribute('dropoff_intensity_limit').recommended_values[0])
    lidar_bp.set_attribute('dropoff_zero_intensity',
                           lidar_bp.get_attribute('dropoff_zero_intensity').recommended_values[0])

    for key in addtion_param:
        lidar_bp.set_attribute(key, addtion_param[key])

    # 创建雷达并绑定回调
    lidar = world.spawn_actor(lidar_bp, transform)
    # world.tick()
    # lidar.listen(lambda data: save_radar_data(data, world))
    lidar.listen(lambda data: sensor_callback(data, sensor_queue, "lidar"))

    # 配置相机传感器
    camera_bp = world.get_blueprint_library().find('sensor.camera.rgb')
    camera_bp.set_attribute('image_size_x', '1920')
    camera_bp.set_attribute('image_size_y', '1080')
    camera_bp.set_attribute('fov', '90')
    for cam_id, transform in camera_loc.items():
        camera = world.spawn_actor(camera_bp, transform)
        # camera.listen(lambda data, camera_id=cam_id: save_camera_data(data, camera_id))
        camera.listen(lambda data, camera_id=cam_id: sensor_callback(data, sensor_queue, camera_id))
        camera_dict[cam_id] = camera

    return lidar, camera_dict


def filter_vehicle_blueprinter(vehicle_blueprints):
    """
    :param vehicle_blueprints: 车辆蓝图
    :return: 过滤自行车后的车辆蓝图
    """
    filtered_vehicle_blueprints = [bp for bp in vehicle_blueprints if 'bike' not in bp.id and
                                   'omafiets' not in bp.id and
                                   'century' not in bp.id and
                                   'vespa' not in bp.id and
                                   'motorcycle' not in bp.id and
                                   'harley' not in bp.id and
                                   'yamaha' not in bp.id and
                                   'kawasaki' not in bp.id and
                                   'mini' not in bp.id]
    return filtered_vehicle_blueprints


# 生成自动驾驶车辆
# def spawn_autonomous_vehicles(world, tm, num_vehicles=30, random_seed=42):
#     # 设置随机种子
#     random.seed(random_seed)
#     np.random.seed(random_seed)
#     tm.set_random_device_seed(random_seed)
#     vehicle_list = []
#     blueprint_library = world.get_blueprint_library()
#     vehicle_blueprints = blueprint_library.filter('vehicle.*')
#     filter_vehicle_blueprints = filter_vehicle_blueprinter(vehicle_blueprints)
#     # 随机选择一个位置
#     spawn_points = world.get_map().get_spawn_points()
#     if len(spawn_points) == 0:
#         print("No spawn points available!")
#         return []
#
#     # 如果蓝图不足，使用颜色来区分
#     num_blueprints = len(filter_vehicle_blueprints)
#     num_colors = 12
#     available_colors = ["255,0,0", "0,255,0", "0,0,255", "255,255,0", "0,255,255", "255,0,255", "128,128,0",
#                         "128,0,128", "0,128,128", "255,165,0", "0,255,255", "255,192,203"]
#     # 生成车辆
#     vehicle_index = 0
#     for _ in range(num_vehicles):
#         # 选择一个随机位置生成车辆
#         transform = spawn_points[np.random.randint(len(spawn_points))]
#         # vehicle_bp = random.choice(filter_vehicle_blueprints)
#         # 选择蓝图，确保每个蓝图的车辆唯一
#         # if vehicle_index < num_blueprints:
#         #     vehicle_bp = filter_vehicle_blueprints[vehicle_index]
#         #     vehicle_index += 1
#         # else:
#         #     # 蓝图用完后，开始使用颜色来区分
#         #     vehicle_bp = filter_vehicle_blueprints[vehicle_index % num_blueprints]
#         #     color = available_colors[vehicle_index % num_colors]
#         #     vehicle_bp.set_attribute('color', color)
#         #     vehicle_index += 1
#
#         if vehicle_index < num_blueprints:
#             vehicle_bp = filter_vehicle_blueprints[vehicle_index]
#             vehicle_index += 1
#         else:
#             found = False
#             attempts = 0
#             while attempts < num_blueprints:
#                 candidate_idx = vehicle_index % num_blueprints
#                 candidate_bp = filter_vehicle_blueprints[candidate_idx]
#                 if candidate_bp.has_attribute('color'):
#                     vehicle_bp = candidate_bp
#                     color = available_colors[vehicle_index % num_colors]
#                     vehicle_bp.set_attribute('color', color)  # 设置颜色
#                     vehicle_index += 1
#                     found = True
#                     break
#                 else:
#                     vehicle_index += 1
#                     attempts += 1
#             if not found:
#                 # 实在找不到支持颜色的蓝图，使用当前蓝图且不设颜色
#                 print("警告：无支持颜色的蓝图可用，使用默认外观")
#                 vehicle_bp = filter_vehicle_blueprints[vehicle_index % num_blueprints]
#                 vehicle_index += 1
#
#         vehicle = world.try_spawn_actor(vehicle_bp, transform)
#         if vehicle is None:
#             continue
#         # 配置自动驾驶
#         # vehicle.set_autopilot(True)  # 启动自动驾驶模式
#         vehicle.set_autopilot(True, tm.get_port())  # 启动自动驾驶模式
#         # 不考虑交通灯
#         tm.ignore_lights_percentage(vehicle, 100)
#         vehicle_list.append(vehicle)
#         print(f"Spawned vehicle: {vehicle.id}")
#
#     return vehicle_list
# 车辆状态：
#   _JUNCTION_CENTERS     路口 ID -> 路口中心（路线半径以它为准）
#   _JUNCTION_WPS         路口 ID -> 该路口的一个 waypoint（构建路线用）
#   _VEHICLE_BPS          可用车辆蓝图
#   _VEHICLE_ROUTE_STATE  actor.id -> {终点, 期望速度, 是否已设速, 是否已刹停}
# 车辆只在开头生成一次，沿固定 tm.set_path 路线行驶，到终点后原地刹停；
# 运行时不做任何销毁/补生成，保证多次运行的场景完全一致。
_JUNCTION_CENTERS = {}
_JUNCTION_WPS = {}
_VEHICLE_BPS = []
_VEHICLE_ROUTE_STATE = {}
# 检测区中心（ego 位置），用于判断车辆是否跑出检测范围
_VEHICLE_DETECTION_ANCHOR = None
# 车型按固定顺序循环分配（而不是随机挑选），保证每次运行的车型序列一致
_VEHICLE_BP_CURSOR = 0

# 路线终点距 ego 的最大距离。检测范围是 ±51.2 m，留 6 m 余量，
# 保证车停稳后整车仍落在点云和标签范围内。
# 起点允许在检测区外：大路口的生成点距中心 60~80 m，车会从区外开进来。
VEHICLE_ROUTE_RADIUS = 45.0
# 车辆走完整条路线所需时间（秒）：落地缓冲 + 500 帧采集，
# 让车辆整个采集过程都在移动，最后在检测区内刹停。
VEHICLE_ROUTE_TRAVEL_TIME = (DATA_MUN + DROP_BUFFER_TIME) * 0.05
VEHICLE_ROUTE_MIN_SPEED = 1.5   # m/s
VEHICLE_ROUTE_MAX_SPEED = 6.0   # m/s
VEHICLE_MAX_MOVEMENT_YAW = 150.0
VEHICLE_PHASE_CONFLICT_DIST = 3.0


def _dist_2d(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def _pick_same_lane(waypoints, ref_wp):
    """next()/previous() 可能返回多条车道，优先取和参考车道相同的一条。"""
    if not waypoints:
        return None
    for wp in waypoints:
        if wp.road_id == ref_wp.road_id and wp.lane_id == ref_wp.lane_id:
            return wp
    for wp in waypoints:
        if wp.lane_id == ref_wp.lane_id:
            return wp
    return waypoints[0]


def _approach_path(entry_wp, spawn_wp, step=2.0):
    """生成点 -> 路口边界，沿进口车道按行驶方向排列。"""
    path = []
    d = _dist_2d(spawn_wp.transform.location, entry_wp.transform.location)
    while d > step:
        prev = entry_wp.previous(d)
        if not prev:
            break
        path.append(_pick_same_lane(prev, spawn_wp).transform.location)
        d -= step
    path.append(entry_wp.transform.location)
    return path


def _junction_path(entry_wp, exit_wp, step=2.0):
    """沿路口内车道链从入口走到出口，返回 (路径点, 是否到达出口)。"""
    exit_loc = exit_wp.transform.location
    points = [entry_wp.transform.location]
    cur = entry_wp
    reached = False
    for _ in range(300):
        if _dist_2d(cur.transform.location, exit_loc) < 3.0:
            reached = True
            break
        nxt = cur.next(step)
        if not nxt:
            break
        nwp = _pick_same_lane(nxt, cur)
        if _dist_2d(nwp.transform.location, cur.transform.location) < 1e-3:
            break
        points.append(nwp.transform.location)
        cur = nwp
    if not reached:
        return points, False
    points.append(exit_loc)
    return points, True


def _exit_path(exit_wp, forward_distance=60.0, step=2.0):
    """出口后沿出口车道延伸；最终会被路线半径截断。"""
    path = []
    cur = exit_wp
    travelled = 0.0
    while travelled < forward_distance:
        nxt = cur.next(step)
        if not nxt:
            break
        nwp = _pick_same_lane(nxt, exit_wp)
        path.append(nwp.transform.location)
        travelled += _dist_2d(cur.transform.location, nwp.transform.location)
        cur = nwp
    return path


def _build_route_path(entry_wp, exit_wp, spawn_wp, junction_points):
    """生成点 -> 路口 -> 出口后延伸，组成完整的固定路线。"""
    path = _approach_path(entry_wp, spawn_wp)
    # junction_points 的第一个点就是入口，approach 末尾已经有了，跳过重复点。
    path.extend(junction_points[1:])
    path.extend(_exit_path(exit_wp))
    return path


def _truncate_path_to_radius(path, anchor, radius):
    """保留路径直到最后一个落在检测区内的点，之后的出口延伸段丢弃。

    起点（生成点）允许在检测区外：大路口入口本身就离 ego 三四十米，
    强行要求整条路径都在半径内会把所有路线都砍成 1 个点。
    车辆从区外开进来，终点留在区内并经 update_route_vehicles 刹停。
    整条路径都不在区内说明该路口不在检测范围，返回空列表以丢弃该 spec。
    """
    last_inside = -1
    for i, point in enumerate(path):
        if _dist_2d(point, anchor) <= radius:
            last_inside = i
    if last_inside < 0:
        return []
    return path[:last_inside + 1]


def _path_length(path):
    return sum(_dist_2d(path[i], path[i + 1])
               for i in range(len(path) - 1))


def _polyline_min_dist(points_a, points_b):
    return min(_dist_2d(a, b) for a in points_a for b in points_b)


def _build_conflict_phases(movements, conflict_dist):
    """按路径冲突给 movement 分组（贪心图着色），返回 {phase: [spec, ...]}。

    同一相位内任意两条路径互不冲突，可以一次全部生成且全程不用换批。
    """
    count = len(movements)
    conflicts = [set() for _ in range(count)]
    for i in range(count):
        for j in range(i + 1, count):
            if _polyline_min_dist(
                    movements[i]["junction_points"],
                    movements[j]["junction_points"]) < conflict_dist:
                conflicts[i].add(j)
                conflicts[j].add(i)

    order = sorted(range(count), key=lambda i: (-len(conflicts[i]), i))
    colors = {}
    for i in order:
        used = {colors[j] for j in conflicts[i] if j in colors}
        color = 0
        while color in used:
            color += 1
        colors[i] = color

    phases = {}
    for i, color in colors.items():
        for spec in movements[i]["specs"]:
            phases.setdefault(color, []).append(spec)
    return phases


def build_route_specs(junction_wp, center, anchor=None,
                      offsets=VEHICLE_SPAWN_OFFSETS,
                      conflict_dist=VEHICLE_PHASE_CONFLICT_DIST):
    """为一个路口构造固定路线：每个进口方向一条，方向随机分布。

    anchor 是检测区中心（ego 位置）；不给时退回用路口中心。
    路线起点统一挪到检测区边缘（距 anchor <= VEHICLE_ROUTE_RADIUS），
    这样采集开始时所有方向的车都在检测范围内，不会只从一个方向开进来。
    每个 spec 含生成位置/朝向、从生成点起的剩余路线、长度和速度。
    """
    if anchor is None:
        anchor = center
    junction_id = junction_wp.junction_id
    specs = []
    seen_movements = set()
    seen_spawns = set()
    for entry_wp, exit_wp in junction_wp.get_junction().get_waypoints(
            carla.LaneType.Driving):
        yaw_diff = abs((exit_wp.transform.rotation.yaw
                        - entry_wp.transform.rotation.yaw + 180.0) % 360.0
                       - 180.0)
        if yaw_diff > VEHICLE_MAX_MOVEMENT_YAW:
            continue
        movement_key = (entry_wp.road_id, entry_wp.lane_id,
                        exit_wp.road_id, exit_wp.lane_id)
        if movement_key in seen_movements:
            continue

        junction_points, reached = _junction_path(entry_wp, exit_wp)
        if not reached:
            continue

        # 路线从进口前 offsets[0] 米开始，先按检测半径截断，
        # 再把起点挪到检测区内，保证车一生成就能被雷达看到
        prev_wps = entry_wp.previous(offsets[0])
        spawn_wp = (_pick_same_lane(prev_wps, entry_wp)
                    if prev_wps else entry_wp)
        path = _truncate_path_to_radius(
            _build_route_path(entry_wp, exit_wp, spawn_wp,
                              junction_points),
            anchor, VEHICLE_ROUTE_RADIUS)
        first_inside = next(
            (i for i, point in enumerate(path)
             if _dist_2d(point, anchor) <= VEHICLE_ROUTE_RADIUS), None)
        if first_inside is None:
            continue
        path = path[first_inside:]
        length = _path_length(path)
        if len(path) < 3 or length < 5.0:
            continue

        # 不同 movement 可能共享同一条进口车道，生成点会重合，
        # 同时生成必然失败，这里只保留第一条
        spawn_key = (round(path[0].x, 1), round(path[0].y, 1))
        if spawn_key in seen_spawns:
            continue
        seen_spawns.add(spawn_key)

        # 生成朝向用路线前两点的方向，避免受生成 waypoint 朝向影响
        yaw = math.degrees(math.atan2(path[1].y - path[0].y,
                                      path[1].x - path[0].x))
        speed = min(VEHICLE_ROUTE_MAX_SPEED,
                    max(VEHICLE_ROUTE_MIN_SPEED,
                        length / VEHICLE_ROUTE_TRAVEL_TIME))
        specs.append({
            "junction_id": junction_id,
            "spawn_location": path[0],
            "rotation": carla.Rotation(yaw=yaw),
            "spawn_dist": _dist_2d(path[0], anchor),
            "path": path,
            "length": length,
            "speed": speed,
        })
        seen_movements.add(movement_key)

    return specs


def _spawn_route_vehicle(world, tm, spec):
    """按 spec 生成一辆车并设置固定路线；失败返回 None。

    起点偶尔会被路口的静态物挡住，依次沿路线前移 6/12 m 再试。
    """
    global _VEHICLE_BP_CURSOR
    if not _VEHICLE_BPS:
        return None
    path = spec["path"]
    for shift in (0, 3, 6):
        if shift and shift >= len(path) - 2:
            continue
        loc = path[shift]
        rotation = spec["rotation"]
        if shift:
            yaw = math.degrees(math.atan2(path[shift + 1].y - loc.y,
                                          path[shift + 1].x - loc.x))
            rotation = carla.Rotation(yaw=yaw)
        spawn_transform = carla.Transform(
            carla.Location(x=loc.x, y=loc.y, z=loc.z + 0.5), rotation)
        vehicle_bp = _VEHICLE_BPS[_VEHICLE_BP_CURSOR % len(_VEHICLE_BPS)]
        _VEHICLE_BP_CURSOR += 1
        vehicle = world.try_spawn_actor(vehicle_bp, spawn_transform)
        if vehicle is None:
            continue

        # 显式绑定到同一 TM 端口，保证每次运行使用同一个控制器实例
        vehicle.set_autopilot(True, tm.get_port())
        tm.ignore_lights_percentage(vehicle, 100)
        tm.ignore_signs_percentage(vehicle, 100)
        # 指定完整路线，车不会在路口随机转向
        tm.set_path(vehicle, path[shift:])
        _VEHICLE_ROUTE_STATE[vehicle.id] = {
            "end": path[-1],
            "desired_speed": spec["speed"],
            "speed_applied": False,
            "parked": False,
            "anchor": _VEHICLE_DETECTION_ANCHOR,
            "entered": False,
        }
        return vehicle
    return None


def spawn_autonomous_vehicles(world, tm, junction_weights, num_vehicles,
                              random_seed=42, ego_location=None):
    """为每个目标路口生成一批固定路线车辆，全程不做销毁/补生成。"""
    global _VEHICLE_BP_CURSOR, _VEHICLE_DETECTION_ANCHOR
    random.seed(random_seed)
    np.random.seed(random_seed)
    vehicle_list = []
    _JUNCTION_CENTERS.clear()
    _JUNCTION_WPS.clear()
    _VEHICLE_ROUTE_STATE.clear()
    _VEHICLE_BP_CURSOR = 0
    _VEHICLE_DETECTION_ANCHOR = ego_location

    carla_map = world.get_map()
    _VEHICLE_BPS[:] = filter_vehicle_blueprinter(
        world.get_blueprint_library().filter('vehicle.*'))

    # 记录各目标路口的一个 waypoint 和中心
    for wp in carla_map.generate_waypoints(distance=2.0):
        if not wp.is_junction or wp.junction_id not in junction_weights:
            continue
        jid = wp.junction_id
        if jid in _JUNCTION_WPS:
            continue
        _JUNCTION_WPS[jid] = wp
        center = wp.get_junction().bounding_box.location
        _JUNCTION_CENTERS[jid] = carla.Location(
            x=center.x, y=center.y, z=center.z)

    # 先为每个目标路口构建固定路线；与 ego 检测范围没有交集的路口直接跳过，
    # 不参与配额——那些路口离 ego 几百米，ego 的点云里本来也看不到。
    route_specs = {}
    for jid, wp in _JUNCTION_WPS.items():
        specs = build_route_specs(
            wp, _JUNCTION_CENTERS[jid], anchor=ego_location)
        if specs:
            route_specs[jid] = specs
        else:
            print(f"路口 {jid}: 固定路线与 ego 检测范围无交集，跳过")

    if not route_specs:
        print("警告: 没有与 ego 检测范围相交的固定路线，未生成车辆！")
        return []

    valid_jids = {jid: w for jid, w in junction_weights.items()
                  if jid in route_specs}

    # 按加权计算各路口车辆配额
    total_weight = sum(valid_jids.values())
    assigned_counts = {}
    remaining_vehicles = num_vehicles
    for jid, weight in valid_jids.items():
        count = int(num_vehicles * weight / total_weight)
        assigned_counts[jid] = count
        remaining_vehicles -= count
    if remaining_vehicles > 0:
        assigned_counts[max(valid_jids, key=valid_jids.get)] += remaining_vehicles

    # 每个进口方向一条路线，固定种子洗牌保证每次运行一致
    for jid, quota in assigned_counts.items():
        specs = list(route_specs[jid])
        random.Random(f"routes-{jid}").shuffle(specs)
        spawned = 0
        failed = 0
        for spec in specs:
            if spawned >= quota:
                break
            vehicle = _spawn_route_vehicle(world, tm, spec)
            if vehicle is not None:
                vehicle_list.append(vehicle)
                spawned += 1
            else:
                failed += 1
        lengths = [spec["length"] for spec in specs]
        speeds = [spec["speed"] for spec in specs]
        print(f"路口 {jid}: 配额 {quota} 辆，随机方向路线 {len(specs)} 条，"
              f"实际生成 {spawned} 辆（失败 {failed}；路线 {min(lengths):.1f}~"
              f"{max(lengths):.1f} m，速度 {min(speeds):.2f}~"
              f"{max(speeds):.2f} m/s）")

    print(f"共生成 {len(vehicle_list)} 辆车，全程沿固定路线行驶，"
          f"不做运行时销毁/补生成。")
    return vehicle_list




def _park_route_vehicle(vehicle, state):
    """退出 TM 并刹停，车辆留在原地但不再销毁。"""
    vehicle.set_autopilot(False)
    vehicle.apply_control(
        carla.VehicleControl(throttle=0.0, brake=1.0))
    state["parked"] = True


def update_route_vehicles(tm, vehicles):
    """每帧更新固定路线车辆：设置速度，到达终点后原地刹停。

    没有销毁/补生成，车辆始终是开头生成的那一批，重复运行场景一致。
    """
    for vehicle in vehicles:
        state = _VEHICLE_ROUTE_STATE.get(vehicle.id)
        if state is None or state["parked"]:
            continue
        try:
            loc = vehicle.get_location()
        except RuntimeError:
            continue

        # HUTB 的 get_speed_limit() 恒为 0，不能用百分比限速——那样车会
        # 一直以 TM 默认速度冲过终点。set_desired_speed 实测单位是 km/h
        # （期望 4.19 m/s 时车跑 1.14 m/s，正好差 3.6 倍），所以要乘 3.6。
        if not state["speed_applied"]:
            if hasattr(tm, 'set_desired_speed'):
                tm.set_desired_speed(
                    vehicle, state["desired_speed"] * 3.6)
                state["speed_applied"] = True
            else:
                limit = vehicle.get_speed_limit()  # km/h
                if limit and limit > 1.0:
                    pct = (state["desired_speed"] * 3.6 / limit - 1.0) * 100.0
                    tm.vehicle_percentage_speed_difference(vehicle, pct)
                    state["speed_applied"] = True

        # 兜底：车已经进过检测区又开出去（例如 TM 在路径终点后恢复
        # 随机驾驶），直接刹停，避免目标从检测区里消失。
        anchor = state.get("anchor")
        if anchor is not None:
            # 留 3 m 余量：路口内避让可能让车短暂偏离路线
            if _dist_2d(loc, anchor) <= VEHICLE_ROUTE_RADIUS + 3.0:
                state["entered"] = True
            elif state["entered"]:
                _park_route_vehicle(vehicle, state)
                continue

        # 到终点后退出 TM 并刹停，保证车辆留在检测区内
        if _dist_2d(loc, state["end"]) <= 3.0:
            _park_route_vehicle(vehicle, state)


def create_pedestrian_generator(world, seed=42):
    # 获取行人蓝图（排除小孩）
    all_walkers = world.get_blueprint_library().filter('walker.pedestrian.*')
    kid_ids = ['walker.pedestrian.0015', 'walker.pedestrian.0016', 'walker.pedestrian.0017']

    adult_bps = [bp for bp in all_walkers if bp.id not in kid_ids]

    # 排序
    adult_bps.sort(key=lambda x: x.id)
    local_rng = random.Random(seed)
    local_rng.shuffle(adult_bps)

    # 使用 yield 输出模型
    for bp in itertools.cycle(adult_bps):
        yield bp


# def get_or_create_pedestrian_script(
#         world,
#         num_pedestrians=50,
#         filepath="HutbCarlaCity_pedestrians_generates_trajectory.json",
#         seed=2024,
#         target_junction_ids=[2121, 398, 576, 626, 510],  #目标路口ID列表
#         radius=35.0,  # 新增：在路口中心多少米范围内生成
#         min_distance=15.0  # 修改：由于是局部生成，起终点距离要求应适当调小，原为30
# ):
#     if os.path.exists(filepath):
#         with open(filepath, 'r') as f:
#             raw_script = json.load(f)
#
#         # 确保加载的非空 json 才会直接返回
#         if len(raw_script) > 0:
#             print(f" 已找到轨迹 ")
#             final_script = []
#             for item in raw_script:
#                 spawn_loc = carla.Location(x=item["spawn_x"], y=item["spawn_y"], z=item["spawn_z"])
#                 dest_loc = carla.Location(x=item["dest_x"], y=item["dest_y"], z=item["dest_z"])
#                 final_script.append({
#                     "spawn_point": carla.Transform(spawn_loc),
#                     "destination": dest_loc,
#                     "speed": item["speed"]
#                 })
#             print(f" 成功加载 {len(final_script)} 名行人的运动轨迹！")
#             return final_script
#
#     # ---- 针对自定义地图的无缝兼容逻辑 ----
#     carla_map = world.get_map()
#     all_wps = carla_map.generate_waypoints(distance=2.0)
#
#     # 1. 解析指定路口 ID 的中心坐标
#     junction_centers = []
#     if target_junction_ids:
#         seen_ids = set()
#         for wp in all_wps:
#             if wp.is_junction:
#                 j = wp.get_junction()
#                 if j.id in target_junction_ids and j.id not in seen_ids:
#                     junction_centers.append(j.bounding_box.location)
#                     seen_ids.add(j.id)
#         if not junction_centers:
#             print(f" 警告：未能在地图中找到指定的路口 ID {target_junction_ids}，将退回全图生成。")
#
#     # 2. 精确筛选位于目标路口范围内的人行道 Waypoint
#     sidewalk_wps = [wp for wp in all_wps if wp.lane_type == carla.LaneType.Sidewalk]
#     base_wps = sidewalk_wps if len(sidewalk_wps) > 0 else all_wps
#
#     if junction_centers:
#         # 只保留在任何一个目标路口半径范围内的人行道点
#         target_wps = [
#             wp for wp in base_wps
#             if any(wp.transform.location.distance(center) <= radius for center in junction_centers)
#         ]
#         if len(target_wps) == 0:
#             print(f" 警告：在指定路口 {radius} 米范围内没找到人行道，自动扩大搜索半径至 {radius * 1.5} 米...")
#             target_wps = [
#                 wp for wp in base_wps
#                 if any(wp.transform.location.distance(center) <= radius * 1.5 for center in junction_centers)
#             ]
#     else:
#         target_wps = base_wps
#
#     def get_location(rng):
#         # 如果是全图生成，优先使用 Navmesh 以保证全图多样性
#         if not junction_centers:
#             loc = world.get_random_location_from_navigation()
#             if loc is not None:
#                 return loc
#
#         # 如果限制在特定路口，全局 Navmesh 采样命中率太低
#         # 直接使用预先筛选的绝对合法的人行道 Waypoint (目标路口范围内)
#         if len(target_wps) > 0:
#             wp = rng.choice(target_wps)
#             # 添加微小的 xy 随机偏移，避免行人完全排成一条直线
#             offset_x = rng.uniform(-0.5, 0.5)
#             offset_y = rng.uniform(-0.5, 0.5)
#             loc = wp.transform.location
#             return carla.Location(x=loc.x + offset_x, y=loc.y + offset_y, z=loc.z + 0.2)
#
#         return None
#
#     # ------------------------------------
#
#     local_rng = random.Random(seed)
#     raw_script = []
#     final_script = []
#     generated_count = 0
#
#     max_attempts = num_pedestrians * 100
#
#     for attempt in range(max_attempts):
#         if generated_count >= num_pedestrians:
#             break
#
#         spawn_point = get_location(local_rng)
#         destination = get_location(local_rng)
#
#         if spawn_point is not None and destination is not None:
#             distance = spawn_point.distance(destination)
#
#             # 使用动态的 min_distance（局部路口生成时距离不能要求太大）
#             if distance >= min_distance:
#                 speed = round(local_rng.uniform(1.1, 1.5), 2)
#
#                 raw_script.append({
#                     "spawn_x": spawn_point.x, "spawn_y": spawn_point.y, "spawn_z": spawn_point.z,
#                     "dest_x": destination.x, "dest_y": destination.y, "dest_z": destination.z,
#                     "speed": speed
#                 })
#
#                 final_script.append({
#                     "spawn_point": carla.Transform(spawn_point),
#                     "destination": destination,
#                     "speed": speed
#                 })
#                 generated_count += 1
#
#     if generated_count < num_pedestrians:
#         print(f"只找到了 {generated_count} 条大于 {min_distance} 米的路线。")
#
#     with open(filepath, 'w') as f:
#         json.dump(raw_script, f, indent=4)
#
#     print(f"轨迹生成完毕！已将 {generated_count} 名行人的轨迹保存在 {filepath}！")
#     return final_script
def _expand_sidewalk_candidates(seed_lanes, anchor, max_dist, step=2.0,
                                ref_z=None):
    """从人行道 waypoint 沿 next/previous 扩展，收集 anchor 附近的位置。

    generate_waypoints 只返回 Driving 车道，直接投影得到的 sidewalk 点
    在 ego 附近只有十几个，不够生成几十个行人。沿人行道每 step 米走一遍，
    可以得到上百个间距均匀、互不重叠的生成点。ref_z 给了就跳过
    高程差超过 2 m 的点，避免沿人行道走到高架/地下层。
    """
    points = {}
    for seed in seed_lanes:
        for direction in ('next', 'previous'):
            cur = seed
            travelled = 0.0
            while travelled <= max_dist * 2.0:
                loc = cur.transform.location
                # 高程不符的点不用，但仍沿链继续走，可能回到同层
                if ((ref_z is None or abs(loc.z - ref_z) <= 2.0)
                        and _dist_2d(loc, anchor) <= max_dist):
                    key = (round(loc.x, 1), round(loc.y, 1))
                    if key not in points:
                        points[key] = (
                            carla.Location(x=loc.x, y=loc.y, z=loc.z + 0.2),
                            cur.transform.rotation.yaw)
                step_wps = getattr(cur, direction)(step)
                if not step_wps:
                    break
                nxt = None
                for cand in step_wps:
                    if (cand.road_id == cur.road_id
                            and cand.lane_id == cur.lane_id):
                        nxt = cand
                        break
                if nxt is None:
                    nxt = step_wps[0]
                d = _dist_2d(nxt.transform.location, cur.transform.location)
                if d < 1e-3:
                    break
                travelled += d
                cur = nxt
    return list(points.values())


def get_or_create_pedestrian_script(
        world,
        num_pedestrians=50,
        filepath=None,  # None 时按当前地图名自动生成，如 HutbCarlaCity_pedestrians_generates_trajectory.json
        seed=2024,
        target_junction_ids=None,  # None 时按地图从 config.py 读取
        radius=52.0,  # 在路口中心多少米范围内找人行道（起点）
        min_distance=30.0,  # 终点全图随机，距离可以要求大一点
        anchor=None,  # ego 位置：给了就只在这个位置附近生成行人
        max_spawn_dist=48.0  # 行人生成点距 anchor 的最大距离
):
    # 地图名同时决定轨迹缓存文件名和目标路口配置
    map_name = world.get_map().name.rsplit('/', 1)[-1]
    if map_name.endswith('.umap'):
        map_name = map_name[:-5]
    if target_junction_ids is None:
        target_junction_ids = get_junction_config(map_name)["pedestrian_junctions"]
    if filepath is None:
        if anchor is not None:
            # 按 ego 坐标单独缓存，避免和“五个路口均分”的旧缓存混用
            filepath = (f"{map_name}_pedestrians_ego_"
                        f"{round(anchor.x)}_{round(anchor.y)}.json")
        else:
            filepath = f"{map_name}_pedestrians_generates_trajectory.json"

    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            raw_script = json.load(f)

        if len(raw_script) > 0:
            print(f" 已找到轨迹文件 {filepath}")
            final_script = []
            used_locs = []
            for item in raw_script:
                spawn_loc = carla.Location(x=item["spawn_x"], y=item["spawn_y"], z=item["spawn_z"])
                # 给了 ego 位置时只保留检测区附近的轨迹
                if (anchor is not None
                        and _dist_2d(spawn_loc, anchor) > max_spawn_dist):
                    continue
                # 旧缓存里存在间距不到 2 m 的重复点，同时生成会因碰撞失败，先过滤掉。
                if any(_dist_2d(spawn_loc, used_loc) < PEDESTRIAN_SPAWN_MIN_DIST
                       for used_loc in used_locs):
                    continue
                used_locs.append(spawn_loc)
                dest_loc = carla.Location(x=item["dest_x"], y=item["dest_y"], z=item["dest_z"])
                final_script.append({
                    "spawn_point": carla.Transform(spawn_loc),
                    "destination": dest_loc,
                    "speed": item["speed"]
                })
            print(f" 成功加载 {len(final_script)} 名行人的运动轨迹！")
            # 缓存里 ego 附近的行人够用就直接返回；anchor 模式下只取
            # 前 num_pedestrians 条，避免人数被之前生成的大缓存撑大
            if final_script and (anchor is None
                                 or len(final_script) >= num_pedestrians):
                if anchor is not None and len(final_script) > num_pedestrians:
                    print(f" 缓存条目多于需求，只使用前 {num_pedestrians} 名")
                    return final_script[:num_pedestrians]
                return final_script
            if anchor is not None:
                print(f" 缓存中 ego 附近只有 {len(final_script)} 名行人，"
                      f"重新生成 {num_pedestrians} 名")

    carla_map = world.get_map()
    all_wps = carla_map.generate_waypoints(distance=2.0)

    # 获取目标路口中心。z 用路口内 waypoint 的平均高程，
    # 避免 baidutest2test 这种高架地图上 bounding_box 的 z 不可靠。
    junction_centers = {}
    junction_z_sums = {}
    junction_z_counts = {}
    if target_junction_ids:
        for wp in all_wps:
            if not wp.is_junction:
                continue
            j_id = wp.junction_id
            if j_id not in target_junction_ids:
                continue
            if j_id not in junction_centers:
                junction_centers[j_id] = wp.get_junction().bounding_box.location
                junction_z_sums[j_id] = 0.0
                junction_z_counts[j_id] = 0
            junction_z_sums[j_id] += wp.transform.location.z
            junction_z_counts[j_id] += 1

        for j_id, center in junction_centers.items():
            if junction_z_counts[j_id] > 0:
                junction_centers[j_id] = carla.Location(
                    x=center.x, y=center.y,
                    z=junction_z_sums[j_id] / junction_z_counts[j_id])

        missing_ids = set(target_junction_ids) - set(junction_centers)
        if missing_ids:
            print(f" 警告：以下目标路口 ID 不在地图中: {sorted(missing_ids)}")
        if not junction_centers:
            print(f" 警告：未能在地图中找到指定的路口 ID，将退回全图生成。")

        # 给了 ego 位置时，只在离 ego 最近的路口附近生成行人，
        # 否则按五个路口均分，ego 所在的检测区里只剩十几个。
        if anchor is not None and junction_centers:
            nearest_id = min(
                junction_centers,
                key=lambda j_id: _dist_2d(junction_centers[j_id], anchor))
            nearest_dist = _dist_2d(junction_centers[nearest_id], anchor)
            if nearest_dist <= 100.0:
                print(f" 行人只生成在离 ego {nearest_dist:.1f} m 的路口 "
                      f"{nearest_id}（原配置 {sorted(junction_centers)}）")
                junction_centers = {nearest_id: junction_centers[nearest_id]}

    # 每个路口收集真正的人行道起点：(carla.Location, 人行道朝向 yaw)
    # 注意：baidutest2test 的 generate_waypoints 只返回 Driving 车道，
    # 不能直接按 LaneType.Sidewalk 过滤，需要从 driving 车道向右找 sidewalk 车道。
    junction_spawn_points = {}
    valid_junction_ids = []

    for j_id, center in junction_centers.items():
        candidates = []
        seen = set()
        seed_lanes = []
        anchor_mode = anchor is not None
        search_center = anchor if anchor_mode else center

        # anchor 模式要先把路口周边的人行道都收进来再沿链扩展；
        # 普通模式下 radius 内找不到就扩大到 1.5 倍
        search_radii = ((max_spawn_dist + 30.0,) if anchor_mode
                        else (radius, radius * 1.5))
        for search_radius in search_radii:
            for wp in all_wps:
                if wp.is_junction:
                    continue
                loc = wp.transform.location
                if math.hypot(loc.x - search_center.x, loc.y - search_center.y) > search_radius:
                    continue
                # 只取与路口同层的点，避免高架/地下人行道
                if abs(loc.z - center.z) > 2.0:
                    continue

                # driving -> shoulder -> ... -> sidewalk
                lane = wp.get_right_lane()
                while lane is not None:
                    if lane.lane_type == carla.LaneType.Sidewalk:
                        sl = lane.transform.location
                        if abs(sl.z - center.z) <= 2.0:
                            key = (round(sl.x, 1), round(sl.y, 1))
                            if key not in seen:
                                seen.add(key)
                                if anchor_mode:
                                    # 先记下人行道 waypoint，稍后沿链扩展
                                    seed_lanes.append(lane)
                                else:
                                    candidates.append((
                                        carla.Location(x=sl.x, y=sl.y, z=sl.z + 0.2),
                                        lane.transform.rotation.yaw))
                        break
                    lane = lane.get_right_lane()

            if anchor_mode:
                if seed_lanes:
                    candidates = _expand_sidewalk_candidates(
                        seed_lanes, anchor, max_spawn_dist, ref_z=center.z)
                if candidates:
                    break
            elif candidates:
                break

        if candidates:
            junction_spawn_points[j_id] = candidates
            valid_junction_ids.append(j_id)
            if anchor_mode:
                print(f" 路口 {j_id} 在 ego {max_spawn_dist:.0f} m 内"
                      f"共 {len(candidates)} 个人行道生成点")
        else:
            print(f" 路口 {j_id} 附近没有满足条件的人行道，将被忽略分配。")

    # 独立起点与终点生成函数
    def get_spawn_location(rng, target_j_id):
        """在指定路口的人行道上生成起点。"""
        if target_j_id in junction_spawn_points:
            loc, _yaw = rng.choice(junction_spawn_points[target_j_id])
            offset_x = rng.uniform(-0.5, 0.5)
            offset_y = rng.uniform(-0.5, 0.5)
            return carla.Location(x=loc.x + offset_x, y=loc.y + offset_y, z=loc.z)

        # 降级：navmesh 随机点（baidutest2test 高程 43~63 m，不能再写死 z <= 2）
        for _ in range(20):
            loc = world.get_random_location_from_navigation()
            if loc is not None:
                return loc

        return None

    def get_destination_location(rng, spawn_point=None):
        """全图随机找终点，确保能散开且距离达标。

        行人在运行时只沿人行道走，终点仅用于距离筛选。anchor 模式下
        改用固定种子的路网 waypoint，避免 navmesh 的全局随机导致
        多次运行时生成的轨迹不一致。
        """
        if anchor is not None and spawn_point is not None:
            for _ in range(20):
                wp = rng.choice(all_wps)
                loc = wp.transform.location + carla.Location(z=0.2)
                if _dist_2d(loc, spawn_point) >= min_distance:
                    return loc
            return carla.Location(x=spawn_point.x + min_distance,
                                  y=spawn_point.y, z=spawn_point.z)
        loc = world.get_random_location_from_navigation()
        if loc is not None:
            return loc
        return rng.choice(all_wps).transform.location + carla.Location(z=0.2)

    # ------------------------------------

    local_rng = random.Random(seed)
    raw_script = []
    final_script = []
    generated_count = 0
    max_attempts = num_pedestrians * 100

    # 打印统计日志
    distribution_stats = {j_id: 0 for j_id in valid_junction_ids}
    # 同一个路口已经用过的起点，避免行人扎堆生成、互相碰撞。
    used_spawn_points = {j_id: [] for j_id in valid_junction_ids}

    for attempt in range(max_attempts):
        if generated_count >= num_pedestrians:
            break

        # 轮询机制：决定当前这个人属于哪个路口
        if valid_junction_ids:
            current_j_id = valid_junction_ids[generated_count % len(valid_junction_ids)]
        else:
            current_j_id = None  # 降级全图

        spawn_point = get_spawn_location(local_rng, current_j_id)
        destination = get_destination_location(local_rng, spawn_point)

        if spawn_point is not None and destination is not None:
            # 同一个路口的起点之间至少间隔 PEDESTRIAN_SPAWN_MIN_DIST 米
            if current_j_id is not None and any(
                    _dist_2d(spawn_point, used_point)
                    < PEDESTRIAN_SPAWN_MIN_DIST
                    for used_point in used_spawn_points[current_j_id]):
                continue

            distance = spawn_point.distance(destination)

            if distance >= min_distance:
                speed = round(local_rng.uniform(1.1, 1.5), 2)

                raw_script.append({
                    "spawn_x": spawn_point.x, "spawn_y": spawn_point.y, "spawn_z": spawn_point.z,
                    "dest_x": destination.x, "dest_y": destination.y, "dest_z": destination.z,
                    "speed": speed
                })

                final_script.append({
                    "spawn_point": carla.Transform(spawn_point),
                    "destination": destination,
                    "speed": speed
                })

                # 记录成功生成的数量
                generated_count += 1
                if current_j_id is not None:
                    distribution_stats[current_j_id] += 1
                    used_spawn_points[current_j_id].append(spawn_point)

    if generated_count < num_pedestrians:
        print(f"只找到了 {generated_count} 条大于 {min_distance} 米的路线。")

    with open(filepath, 'w') as f:
        json.dump(raw_script, f, indent=4)

    print(f"轨迹生成完毕！已成功保存 {generated_count} 名行人的轨迹到 {filepath}。")
    if distribution_stats:
        print(f" 路口均分统计: {distribution_stats}")

    return final_script


# 行人沿人行道行走的状态：{walker_id: {"sign": ±1, "speed": m/s}}
# 行人只生成一次，在 sidewalk 尽头自动掉头，不做销毁/补生成。
_PEDESTRIAN_WALK_STATE = {}

# 行人活动的中心（ego 位置）与允许走远的最大半径。
# 超过半径就掉头往回走，保证行人始终留在检测区内。
_PEDESTRIAN_DETECTION_ANCHOR = None
PEDESTRIAN_WALK_RADIUS = 48.0


def get_sidewalk_target_ahead(carla_map, walker, sign, distance=3.0):
    """取行人在人行道上前方 distance 米处的点，用于纠偏。

    sign=+1 沿车道 next() 方向，sign=-1 沿 previous() 方向。
    走到人行道尽头（next/previous 为空）时自动掉头并翻转 sign，
    这样行人不会顺着人行道尽头走进路口或横穿马路。
    """
    loc = walker.get_location()
    wp = carla_map.get_waypoint(loc, project_to_road=True,
                                lane_type=carla.LaneType.Sidewalk)
    if wp is None:
        return None, sign
    # 高架地图上同一 xy 可能有多层道路，投到别的高程层就不用它纠偏。
    if abs(wp.transform.location.z - loc.z) > 3.0:
        return None, sign

    ahead = wp.next(distance) if sign > 0 else wp.previous(distance)
    if not ahead:
        sign = -sign
        ahead = wp.next(distance) if sign > 0 else wp.previous(distance)
    if not ahead:
        return None, sign
    return ahead[0].transform.location, sign


def steer_pedestrian(walker, target_location, speed):
    """让行人朝 target_location 方向走。"""
    loc = walker.get_location()
    dx = target_location.x - loc.x
    dy = target_location.y - loc.y
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return
    walker.apply_control(carla.WalkerControl(
        direction=carla.Vector3D(x=dx / dist, y=dy / dist, z=0.0),
        speed=speed))


def update_pedestrians(world):
    """每个 tick 调用一次，让所有行人沿人行道持续纠偏。"""
    carla_map = world.get_map()
    active_ids = set()
    for walker in world.get_actors().filter('walker.pedestrian.*'):
        active_ids.add(walker.id)
        state = _PEDESTRIAN_WALK_STATE.get(walker.id)
        if state is None:
            continue

        # 走远超过半径就掉头往回走。用一个 returning 标记避免在
        # 边界上每帧翻转方向来回抖动。
        if _PEDESTRIAN_DETECTION_ANCHOR is not None:
            d_anchor = _dist_2d(walker.get_location(),
                                _PEDESTRIAN_DETECTION_ANCHOR)
            if not state.get("returning", False):
                if d_anchor > PEDESTRIAN_WALK_RADIUS:
                    state["sign"] = -state["sign"]
                    state["returning"] = True
            elif d_anchor < PEDESTRIAN_WALK_RADIUS - 8.0:
                state["returning"] = False

        target_loc, state["sign"] = get_sidewalk_target_ahead(
            carla_map, walker, state["sign"])
        if target_loc is not None:
            steer_pedestrian(walker, target_loc, state["speed"])

    # 清理已经销毁的行人状态
    for walker_id in list(_PEDESTRIAN_WALK_STATE.keys()):
        if walker_id not in active_ids:
            _PEDESTRIAN_WALK_STATE.pop(walker_id, None)


def _prepare_pedestrian_spawn_transform(carla_map, script_data):
    """确保行人生成点落在人行道上，返回可用的 Transform；不可用返回 None。"""
    spawn_transform = script_data["spawn_point"]
    spawn_loc = spawn_transform.location
    sidewalk_wp = carla_map.get_waypoint(
        spawn_loc, project_to_road=True,
        lane_type=carla.LaneType.Sidewalk)
    if sidewalk_wp is None:
        print(f"[警告] 行人出生点 {spawn_loc} 附近没有可用人行道，跳过")
        return None

    wp_loc = sidewalk_wp.transform.location
    # 高架地图上投影可能落到另一层道路，此时保留缓存中的原始高度，
    # 否则行人会被放到几十米外的桥上或桥下。
    if abs(wp_loc.z - spawn_loc.z) > 2.0:
        return spawn_transform

    if (math.hypot(spawn_loc.x - wp_loc.x, spawn_loc.y - wp_loc.y) > 0.8
            or abs(spawn_loc.z - (wp_loc.z + 0.2)) > 0.5):
        return carla.Transform(
            carla.Location(x=wp_loc.x, y=wp_loc.y, z=wp_loc.z + 0.2),
            sidewalk_wp.transform.rotation)
    return spawn_transform


# 行人生成兜底：部分人行道生成点会被路缘、低矮设施挡住，
# 抬高一点或沿人行道挪一点再试。顺序固定，多次运行结果一致。
_PEDESTRIAN_SPAWN_Z_LADDER = (0.0, 0.3, 0.6, 0.9, 1.2)
_PEDESTRIAN_SPAWN_ALONG_LADDER = (0.0, 1.0, -1.0, 2.0, -2.0)


def _spawn_pedestrian_with_fallback(world, blueprint, carla_map,
                                    spawn_transform):
    """生成行人，失败时按固定的 z / 沿道偏移阶梯重试。"""
    loc = spawn_transform.location
    sidewalk_wp = carla_map.get_waypoint(
        loc, project_to_road=True, lane_type=carla.LaneType.Sidewalk)
    yaw = (math.radians(sidewalk_wp.transform.rotation.yaw)
           if sidewalk_wp is not None else 0.0)
    for dz in _PEDESTRIAN_SPAWN_Z_LADDER:
        for along in _PEDESTRIAN_SPAWN_ALONG_LADDER:
            cand = carla.Location(
                x=loc.x + along * math.cos(yaw),
                y=loc.y + along * math.sin(yaw),
                z=loc.z + dz)
            actor = world.try_spawn_actor(
                blueprint, carla.Transform(cand, spawn_transform.rotation))
            if actor is not None:
                return actor
    return None


# 生成随机运动行人
def spawn_autonomous_pedestrians(world, num_pedestrians=50, random_seed=20,
                                 target_junction_ids=None, ego_location=None):
    global _PEDESTRIAN_DETECTION_ANCHOR
    random.seed(random_seed)
    np.random.seed(random_seed)
    pedestrian_list = []
    _PEDESTRIAN_WALK_STATE.clear()
    # 给了 ego 位置就在它附近生成，并让行人始终留在检测区内
    _PEDESTRIAN_DETECTION_ANCHOR = ego_location

    auto_pedestrian_script = get_or_create_pedestrian_script(
        world, num_pedestrians, target_junction_ids=target_junction_ids,
        anchor=ego_location)
    pedestrian_gen = create_pedestrian_generator(world, seed=2024)
    carla_map = world.get_map()
    sign_rng = random.Random(random_seed + 1)

    skipped = 0
    failed = 0
    for script_data in auto_pedestrian_script:
        spawn_transform = _prepare_pedestrian_spawn_transform(
            carla_map, script_data)
        if spawn_transform is None:
            skipped += 1
            continue

        blueprint = next(pedestrian_gen)
        walker_actor = _spawn_pedestrian_with_fallback(
            world, blueprint, carla_map, spawn_transform)
        if walker_actor:
            pedestrian_list.append(walker_actor)
            # 随机选择沿人行道的正/反方向，速度沿用轨迹缓存中的值
            sign = 1 if sign_rng.random() < 0.5 else -1
            _PEDESTRIAN_WALK_STATE[walker_actor.id] = {
                "sign": sign,
                "speed": script_data["speed"],
            }
            print(f"Spawned pedestrian: {walker_actor.id} "
                  f"(sidewalk, sign={sign})")
        else:
            failed += 1

    print(f"行人生成完成：成功 {len(pedestrian_list)} 个，"
          f"跳过 {skipped} 个，生成失败 {failed} 个，"
          f"请求 {len(auto_pedestrian_script)} 个")

    world.tick()

    # 出生后立即按人行道方向给一次初始控制，后续由主循环持续纠偏
    for walker_actor in pedestrian_list:
        state = _PEDESTRIAN_WALK_STATE.get(walker_actor.id)
        if state is None:
            continue
        target_loc, state["sign"] = get_sidewalk_target_ahead(
            carla_map, walker_actor, state["sign"])
        if target_loc is not None:
            steer_pedestrian(walker_actor, target_loc, state["speed"])

    return pedestrian_list


def spawn_v2x_sensors(world, lidar_transform, z_height=2.57):
    sensors = {}  # 字典

    # # 用字典直接给坐标命名，明确区分
    # coordinates = {
    #     "v2x_back": (-7.0, 0.0),
    #     "v2x_front": (7.0, 0.0),
    #     "v2x_front_left": (7.0, 4.0),
    #     "v2x_front_right": (7.0, -4.0),
    #     "v2x_left": (0.0, 4.0),
    #     "v2x_right": (0.0, -4.0),
    #     "v2x_point": (0.5, 0.5)
    # }
    with open(config_path, "r", encoding="utf-8") as f:
        raw_coordinates = json.load(f)

    # 将 JSON 里的列表 [-7.0, 0.0] 转换回 Python 的元组 (-7.0, 0.0)
    coordinates = {key: tuple(value) for key, value in raw_coordinates.items()}

    # 获取传感器蓝图
    bp = world.get_blueprint_library().find('sensor.other.v2x_custom')
    # 定义通信频道
    bp.set_attribute("channel_id", "5")

    for name, (x, y)in coordinates.items():
        # 直接使用原始坐标
        location = carla.Location(x=x, y=y, z=z_height)
        transform = carla.Transform(location)
        # 生成V2X传感器
        sensor = world.spawn_actor(bp, transform)
        # 激活传感器
        sensor.listen(lambda data: do_nothing(data))
        # 将生成的传感器以名字存入字典
        sensors[name] = sensor

    return sensors

def do_nothing(data):
    pass

def spawn_v2x_receiver(world, quantize_scale, town_folder):
    location = carla.Location(x=75.5, y=-283, z=2.62)
    transform = carla.Transform(location, carla.Rotation(yaw=0))

    # 获取传感器蓝图
    bp = world.get_blueprint_library().find('sensor.other.v2x_custom')
    # 定义通信频道
    bp.set_attribute("channel_id", "5")
    # 生成传感器
    receiver = world.spawn_actor(bp, transform)
    receiver.listen(lambda data: _on_v2x_received(data, quantize_scale, town_folder))

    return receiver

def _on_v2x_received(event, quantize_scale, town_folder):
    """
    接收端回调函数：将所有帧的数据保存在同一个文件夹下的独立 txt 中
    """
    if event.get_message_count() == 0:
        return

    for i, custom_data in enumerate(event):
        try:
            # 获取底层数据
            parsed_data = custom_data.get()
            raw_payload = None
            text_payload = ""
            is_binary_feature = False

            # 智能提取数据载体
            if isinstance(parsed_data, dict):
                raw_payload = parsed_data.get("Message", {}).get("Message", {}).get("Bytes", "")
            else:
                raw_payload = parsed_data

            if isinstance(raw_payload, (bytes, bytearray)):
                try:
                    text_payload = raw_payload.decode('utf-8')
                except UnicodeDecodeError:
                    is_binary_feature = True
            elif isinstance(raw_payload, str):
                text_payload = raw_payload
            else:
                continue

            if is_binary_feature:
                try:
                    frame_id, junc_id, camera_id, number, feature_bytes = struct.unpack('<i 5s 20s i 24s',  raw_payload)
                    camera_id = camera_id.decode('utf-8').strip('\x00')
                    junc_id = junc_id.decode('utf-8').strip('\x00')

                    # 反量化恢复 24 维浮点特征
                    quantized_feature = np.frombuffer(feature_bytes, dtype=np.int8)
                    feature_24d = quantized_feature.astype(np.float32) / quantize_scale

                    # 保存为.txt文件
                    BASE_SAVE_DIR = f"{town_folder}/v2x_logs"
                    os.makedirs(BASE_SAVE_DIR, exist_ok=True)
                    txt_file_path = os.path.join(BASE_SAVE_DIR, f"frame_{frame_id:06d}.txt")
                    feat_str = ", ".join([f"{v:.3f}" for v in feature_24d])

                    with open(txt_file_path, "a", encoding="utf-8") as f:
                        log_line = (f"路口号: {junc_id}, "
                                    f"相机编号: {camera_id}, "
                                    f"编号: {number}, "
                                    f"24维特征: [{feat_str}]\n")
                        f.write(log_line)

                except struct.error as e:
                    print(f" [二进制解包失败] 长度不匹配: {e}")

                # 二进制数据处理完毕，跳过下方的文本处理逻辑
                continue


            # 解析逗号分隔的 "帧ID,发送时间"
            if ',' not in text_payload:
                continue

            data_list = text_payload.split(',')
            # data_length = len(data_list)
            data_class = data_list[-1]
            # 点云数据
            if data_class == "ptd":
                frame_id_str, junc, x, y, z, l, w, h, yaw, send_time_str, data_type = text_payload.split(',')
                frame_id = int(frame_id_str)
                send_time = float(send_time_str)

                # 计算当前延迟
                receive_time = time.time() - extra_time
                latency_ms = (receive_time - send_time) * 1000

                # 直接在总文件夹下生成对应的 txt 文件路径
                BASE_SAVE_DIR = f"{town_folder}/v2x_latency_logs"
                txt_file_path = os.path.join(BASE_SAVE_DIR, f"frame_{frame_id:06d}.txt")

                with open(txt_file_path, "a", encoding="utf-8") as f:
                    log_line = (f"路口号: {junc}, "
                                f"x: {x}, "
                                f"y: {y}, "
                                f"z: {z}, "
                                f"l: {l}, "
                                f"w: {w}, "
                                f"h: {h}, "
                                f"yaw: {yaw}, "
                                f"发送时间: {send_time}, "
                                f"接收时间: {receive_time}, "
                                f"延迟(ms): {latency_ms:.2f}, "
                                f"数据类型: {data_type}\n")
                    f.write(log_line)

            # 图片数据
            elif data_class == "img":
                frame_id_str, junc, camera_id, final_type, send_time_str, x, y, w, h, number, data_type = text_payload.split(',')
                frame_id = int(frame_id_str)
                send_time = float(send_time_str)

                # 计算当前延迟
                receive_time = time.time() - extra_time
                latency_ms = (receive_time - send_time) * 1000

                # 直接在总文件夹下生成对应的 txt 文件路径
                BASE_SAVE_DIR = f"{town_folder}/v2x_latency_logs"
                txt_file_path = os.path.join(BASE_SAVE_DIR, f"frame_{frame_id:06d}.txt")

                with open(txt_file_path, "a", encoding="utf-8") as f:
                    log_line = (f"路口号: {junc}, "
                                f"相机编号: {camera_id}, "
                                f"编号: {number}, "
                                f"类别: {final_type}, "
                                f"x: {x}, "
                                f"y: {y}, "
                                f"w: {w}, "
                                f"h: {h}, "
                                f"发送时间: {send_time}, "
                                f"接收时间: {receive_time}, "
                                f"延迟(ms): {latency_ms:.2f}, "
                                f"数据类型: {data_type}\n")
                    f.write(log_line)

        except ValueError as e:
            pass
        except Exception as e:
            print(f" [解析与保存报错]: {e}")


def destroy_actor(lidar, camera_dict, vehicles, sensor_queue, pedestrians):
    """销毁本脚本创建的所有 actor。

    任何一步失败都不能中断后续清理；参数允许为 None/空，
    这样异常退出时也能在 finally 里安全调用。
    """
    if lidar is not None:
        try:
            lidar.stop()  # 确保停止传感器线程
            lidar.destroy()  # 销毁雷达传感器
        except RuntimeError:
            pass

    # 同样处理相机传感器
    for camera in (camera_dict or {}).values():
        if camera is not None:
            try:
                camera.stop()  # 停止相机传感器
                camera.destroy()  # 销毁相机传感器
            except RuntimeError:
                pass

    for actor in list(vehicles or []) + list(pedestrians or []):
        try:
            if actor.is_alive:
                actor.destroy()
        except RuntimeError:
            pass

    # 清空队列
    if sensor_queue is not None:
        while not sensor_queue.empty():
            try:
                sensor_queue.get_nowait()
            except queue.Empty:
                break


# python用法
# 创建保存雷达数据的文件夹
def create_radar_folder_py(town_folder, junc):
    folder_name = os.path.join("train_data", town_folder, junc, "points")
    # 检查文件夹是否已存在，若不存在则创建
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)
        print(f"Created folder: {folder_name}")
    return folder_name

# def create_radar_folder(junc, town_folder):
#     folder_name = f"{town_folder}/{junc}"
#     # 检查文件夹是否已存在，若不存在则创建
#     if not os.path.exists(folder_name):
#         os.makedirs(folder_name)
#         print(f"Created folder: {folder_name}")
#     return folder_name
# 创建保存标签数据的文件夹
def create_label_folder(town_folder, junc):
    folder_name = os.path.join("train_data", town_folder, junc, "labels")
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)
        print(f"Created folder: {folder_name}")
    return folder_name

def recognize_vehicle_class(vehicle):
    blueprint = vehicle.type_id.lower()  # 获取车辆的蓝图名称并转换为小写
    # 定义需要识别为卡车的特定蓝图ID
    Truck_blueprints = [
        'vehicle.carlamotors.carlacola',
        'vehicle.carlamotors.european_hgv',
        'vehicle.tesla.cybertruck',
        'vehicle.carlamotors.firetruck',
        'vehicle.mitsubishi.fusorosa'
    ]
    # 检查蓝图名称是否在卡车列表中
    if blueprint in Truck_blueprints:
        return 'Truck'
    else:
        return "Car"


# def run_shell_script():
#     # 定义脚本的绝对路径
#     script_path = "/home/yons/object_detection.sh"
#
#     # 定义工作目录
#     work_dir = "/mnt/mydrive/traffic_twin/waypoint_control/multi_obj_track"
#     print("开始执行 Shell 脚本...")
#     # 记录开始时间 (高精度)
#     start_time = time.time()
#     try:
#         # 使用 subprocess.run 执行脚本
#         # cwd=work_dir 确保脚本是在 OpenPCDet 根目录下运行的
#         # capture_output=True 可以截获脚本在终端打印的信息
#         result = subprocess.run(
#             ["bash", script_path],
#             cwd=work_dir,
#             capture_output=True,
#             text=True,
#             check=True
#         )
#
#         print(" 脚本执行成功！输出如下：")
#         print(result.stdout)
#         # 记录结束时间
#         end_time = time.time()
#         # 计算耗时
#         duration = end_time - start_time
#         return duration
#
#     except subprocess.CalledProcessError as e:
#         print(" 脚本执行失败！")
#         print(f"错误信息：\n{e.stderr}")


def run_shell_script():
    # 定义脚本的绝对路径
    script_path = "/home/yons/object_detection.sh"
    # 定义工作目录
    work_dir = "/mnt/mydrive/traffic_twin/waypoint_control/multi_obj_track"

    print("开始执行检测流程...")

    # 记录开始时间 (高精度)
    start_time = time.time()

    try:
        subprocess.run(
            ["bash", script_path],
            cwd=work_dir,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True
        )

        # 记录结束时间并计算耗时
        end_time = time.time()
        duration = end_time - start_time
        return duration

    except subprocess.CalledProcessError:
        print(" 脚本执行失败！")
        return -1


def init_resnet50_extractor():
    """
    初始化并返回 ResNet50 模型、预处理流程和运行设备。
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 加载 ResNet50 预训练模型
    resnet50 = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    # 去掉全连接层，使其输出 2048 维的特征向量
    resnet50.fc = torch.nn.Identity()

    resnet50 = resnet50.to(device)
    resnet50.eval()  # 切换到评估模式

    # 定义预处理流程
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    return resnet50, preprocess, device


# 主函数
def main():
    argparser = argparse.ArgumentParser(
        description=__doc__)
    argparser.add_argument(
        '--host',
        metavar='H',
        default='127.0.0.1',
        help='IP of the host server (default: 127.0.0.1)')
    argparser.add_argument(
        '-p', '--port',
        metavar='P',
        default=2000,
        type=int,
        help='TCP port to listen to (default: 2000)')
    argparser.add_argument(
        '-n', '--number-of-vehicles',
        metavar='N0',
        default=120,
        type=int,
        help='Number of vehicles (default: 30)')
    argparser.add_argument(
        '-w', '--wait',
        action='store_true',
        default=False,
        help='Whether to wait vehicle reach(default: False)')
    argparser.add_argument(
        '-t', '--town',
        metavar='TOWN',
        default='HutbCarlaCity',
        choices=town_configurations.keys(),  # 限制用户只能输入已定义的城镇名
        help='Name of the town to use (e.g., Town01, Town10HD_Opt, HutbCarlaCity)'
    )
    argparser.add_argument(
        '-i', '--intersection',
        metavar='INTERSECTION',
        default='road_intersection_5',  # 默认路口
        help='Name of the intersection within the town (default: road_intersection_1)'
    )
    args = argparser.parse_args()

    # 连接到Carla服务器
    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)

    # 重新加载地图，重置仿真时间
    world = client.load_world(args.town, True)
    # 仿真设置
    settings = world.get_settings()
    settings.fixed_delta_seconds = 0.05
    settings.synchronous_mode = True
    world.apply_settings(settings)
    # 天气参数
    new_weather = carla.WeatherParameters(
        cloudiness=20.000000,
        precipitation=0.000000,
        precipitation_deposits=0.000000,
        wind_intensity=10.000000,
        sun_azimuth_angle=300.000000,
        sun_altitude_angle=45.000000,
        fog_density=2.000000,
        fog_distance=0.750000,
        fog_falloff=0.100000,
        wetness=0.000000,
        scattering_intensity=1.000000,
        mie_scattering_scale=0.030000,
        rayleigh_scattering_scale=0.033100,
        dust_storm=0.000000)
    world.set_weather(new_weather)
    print("Connected to Carla server!")

    # 创建交通管理器
    tm = client.get_trafficmanager(8000)
    # 固定 TM 的随机决策序列，同一地图多次运行的交通流行为一致（场景级可复现）
    tm.set_random_device_seed(20)
    tm.set_synchronous_mode(True)
    addtion_param = {
        'channels': '128',
        'range': '200',
        'points_per_second': '4000000',
        'rotation_frequency': '20'
    }

    # 加载所需的所有模型
    model = YOLO('yolov8n.pt')
    resnet_model, img_preprocess, compute_device = init_resnet50_extractor()
    pca_data = joblib.load("v2x_pca_model_hutb.pkl")
    pca_model = pca_data['pca_model']
    quantize_scale = pca_data['quantize_scale']
    print("模型加载完成！")

    # 开启子进程
    # 设置为 spawn 启动模式
    multiprocessing.set_start_method("spawn", force=True)

    input_queue = multiprocessing.Queue()
    output_queue = multiprocessing.Queue()

    p = multiprocessing.Process(
        target=yolo_worker, args=(input_queue, output_queue)
    )
    p.start()

    # 初始化为空：无论 try 内哪一步抛异常，finally 都能安全清理
    lidar = None
    camera_dict = {}
    sensor_queue = None
    vehicles = []
    pedestrians = []

    try:
        # 设置随机种子
        random_seed = 20
        intersection_config = town_configurations[args.town][args.intersection]
        ego_transform = intersection_config.ego_vehicle_position
        camera_loc = intersection_config.camera_positions
        # 目标路口按当前地图从 config.py 读取：
        # HutbCarlaCity 与 baidutest2test 的路口 ID 和比例不同。
        junction_cfg = get_junction_config(world.get_map().name)
        target_junction_weights = junction_cfg["vehicle_weights"]
        pedestrian_junctions = junction_cfg["pedestrian_junctions"]
        print(f"当前地图目标路口: 车辆权重 {target_junction_weights}，行人路口 {pedestrian_junctions}")
        # 先生成固定路线的自动驾驶车辆（全程不销毁/补生成）
        vehicles = spawn_autonomous_vehicles(
            world, tm, target_junction_weights,
            num_vehicles=args.number_of_vehicles,
            random_seed=random_seed,
            ego_location=ego_transform.location)
        # 生成随机运动行人：只在 ego 所在检测区附近的人行道上生成，
        # 一个路口 10 个左右，检测区内不会太拥挤
        pedestrians = spawn_autonomous_pedestrians(
            world, num_pedestrians=10, random_seed=20,
            target_junction_ids=pedestrian_junctions,
            ego_location=ego_transform.location)
        # 启动行人碰撞
        for pedestrian in pedestrians:
            if "walker.pedestrian." in pedestrian.type_id:
                pedestrian.set_collisions(True)
                pedestrian.set_simulate_physics(True)

        lidar_transform = carla.Transform(
            carla.Location(x=ego_transform.location.x, y=ego_transform.location.y, z=ego_transform.location.z + 0.82),
            ego_transform.rotation)
        # 获取雷达到世界的变换矩阵（4x4矩阵）
        lidar_to_world = np.array(lidar_transform.get_matrix())
        lidar_to_world_inv = np.linalg.inv(lidar_to_world)

        # 对于两个路口的测试，第二个路口需要等待车辆到达后开始记录数据
        # if args.wait:
        #     # 记录第二路口数据时，等待车辆到达后开始记录
        #     for _ in range(WAITE_NEXT_INTERSECTION_TIME):
        #         world.tick()
        #         time.sleep(0.05)
        town_folder = create_town_folder(args.town)
        junc = rename_intersection(args.intersection)
        # 等待车辆落地开始行驶后再开始收集数据集
        for drop_idx in range(DROP_BUFFER_TIME):
            if drop_idx % PEDESTRIAN_STEER_INTERVAL == 0:
                update_pedestrians(world)
            update_route_vehicles(tm, vehicles)
            world.tick()
            time.sleep(0.05)
        sensor_queue = Queue()
        # 启动相机、雷达传感器
        lidar, camera_dict = setup_sensors(world, addtion_param, sensor_queue, lidar_transform, camera_loc)
        # 生成并启动V2X数据传输端
        sensors = spawn_v2x_sensors(world, lidar_transform, z_height=2.62)
        # 生成并启动V2X数据收集端
        receiver = spawn_v2x_receiver(world, quantize_scale, town_folder)
        # 定义保存数据的唯一总文件夹
        BASE_SAVE_DIR = f"{town_folder}/v2x_latency_logs"
        # 在程序启动时，确保总文件夹存在（如果不存在则创建）
        os.makedirs(BASE_SAVE_DIR, exist_ok=True)
        actual_vehicle_num = []
        actual_pedestrian_num = []
        all_vehicle_labels = []
        all_pedestrian_labels = []
        vehicles_traj = {}
        pedestrians_traj = {}
        all_system_uptime = []
        folder_index = 0
        # 设置变量
        num = 0
        for _ in range(DATA_MUN):
            if folder_index % PEDESTRIAN_STEER_INTERVAL == 0:
                update_pedestrians(world)
            update_route_vehicles(tm, vehicles)
            world.tick()
            system_uptime_start = time.time() - extra_time
            num += 1
            actor_list_vehicle = world.get_actors().filter('vehicle.*')
            for actor in actor_list_vehicle:
                vehicle_id = actor.id
                location = actor.get_location()
                x = location.x,
                y = location.y,
                z = location.z,
                # 如果该车辆ID不存在于字典中，则初始化一个空列表
                if vehicle_id not in vehicles_traj:
                    vehicles_traj[vehicle_id] = [[x, y, z]]
                else:
                    vehicles_traj[vehicle_id].append([x, y, z])

            actor_list_walker = world.get_actors().filter('walker.*')
            for actor in actor_list_walker:
                pedestrian_id = actor.id
                location = actor.get_location()
                x = location.x,
                y = location.y,
                z = location.z,
                # 如果该行人ID不存在于字典中，则初始化一个空列表
                if pedestrian_id not in pedestrians_traj:
                    pedestrians_traj[pedestrian_id] = [[x, y, z]]
                else:
                    pedestrians_traj[pedestrian_id].append([x, y, z])
            # 同步保存多传感器数据
            file_num = f"{folder_index:06d}"
            for _ in range(1 + len(camera_dict)):
                data, sensor_name = sensor_queue.get(True, 1.0)
                if "lidar" in sensor_name:  # lidar数据
                    save_radar_data(data, world, ego_transform, actual_vehicle_num, actual_pedestrian_num, lidar_to_world_inv, all_vehicle_labels, all_pedestrian_labels, junc, town_folder, file_num, sensors, num)
                else:
                    save_camera_data(data, sensor_name, junc, town_folder, model, sensors, num, pca_model, quantize_scale, resnet_model, img_preprocess, compute_device, input_queue, output_queue, p)
            # time.sleep(0.05)
            folder_index += 1
            system_uptime_end = time.time() - extra_time
            system_uptime = system_uptime_end - system_uptime_start
            print(system_uptime)
            # all_system_uptime.append(system_uptime)


        # 保存车辆数据
        folder_name = f"{town_folder}/{junc}/vehicle_data"
        # 检查文件夹是否已存在，若不存在则创建
        if not os.path.exists(folder_name):
            os.makedirs(folder_name)
            print(f"Created folder: {folder_name}")
        file_path = os.path.join(folder_name, "vehicle_count.mat")
        # 将时间戳和车辆数量追加保存到txt文件中
        vehicle_data = np.array(actual_vehicle_num)
        # 保存数据为 mat 文件
        scipy.io.savemat(file_path, {"vehicle_data": vehicle_data})

        flattened_data = [item for sublist in all_vehicle_labels for item in sublist]
        processed_data = []

        # for entry in flattened_data:
        #     timestamp, vehicle_id, position_with_dims = entry
        #     x, y, z, length, width, height = position_with_dims
        #     position = (x, y, z)
        #     box = (length, width, height)
        #     processed_data.append({
        #         'Time': timestamp,
        #         'TruthID': vehicle_id,
        #         'Position': position,
        #         'Box': box
        #     })
        for entry in flattened_data:
            timestamp, vehicle_id, position_with_dims = entry

            # 判断是否为空帧
            if vehicle_id is None or position_with_dims is None:
                # 空帧：直接把字段设为空列表 []
                processed_data.append(
                    {"Time": timestamp, "TruthID": [], "Position": [], "Box": []}
                )
            else:
                # 有车帧：安全解包
                x, y, z, length, width, height = position_with_dims
                processed_data.append(
                    {
                        "Time": timestamp,
                        "TruthID": vehicle_id,
                        "Position": (x, y, z),
                        "Box": (length, width, height),
                    }
                )

        truths = np.array(processed_data, dtype=object)
        file_path = os.path.join(folder_name, "truths.mat")
        scipy.io.savemat(file_path, {'truths': truths})

        # 保存全部车辆ground_truth
        ground_truth_file_path = os.path.join(town_folder, "vehicle_ground_truth.mat")
        # 转换为MATLAB兼容格式
        # 转换为目标结构
        mat_data = []
        for vehicle_id, trajectory in vehicles_traj.items():
            # 创建结构化数组
            vehicle_struct = np.zeros((1,), dtype=[
                ('vehicleID', np.uint32),
                ('wrl_pos', 'O')  # 'O'表示Python对象
            ])

            # 填充数据 - 关键修正点
            vehicle_struct[0]['vehicleID'] = np.uint32(vehicle_id)
            # 确保轨迹是二维数组
            trajectory_array = np.array(trajectory, dtype=np.float64)
            if trajectory_array.ndim == 1:
                trajectory_array = trajectory_array.reshape(-1, 3)
            vehicle_struct[0]['wrl_pos'] = trajectory_array

            mat_data.append(vehicle_struct)

        # 转换为MATLAB兼容的cell数组
        # 关键修正：使用np.empty而不是np.array
        cell_array = np.empty((1, len(mat_data)), dtype=object)
        for i, item in enumerate(mat_data):
            cell_array[0, i] = item

        # 保存为MAT文件
        scipy.io.savemat(ground_truth_file_path,
                         {'vehicle_cells': cell_array},
                         format='5',
                         do_compression=True,
                         long_field_names=True)  # 确保MATLAB兼容性


        # 保存行人数据
        folder_name = f"{town_folder}/{junc}/pedestrian_data"
        # 检查文件夹是否已存在，若不存在则创建
        if not os.path.exists(folder_name):
            os.makedirs(folder_name)
            print(f"Created folder: {folder_name}")
        file_path = os.path.join(folder_name, "pedestrian_count.mat")
        # 将时间戳和行人数量追加保存到txt文件中
        pedestrian_data = np.array(actual_pedestrian_num)
        # 保存数据为 mat 文件
        scipy.io.savemat(file_path, {"pedestrian_data": pedestrian_data})

        flattened_data = [item for sublist in all_pedestrian_labels for item in sublist]
        processed_data = []

        # for entry in flattened_data:
        #     timestamp, pedestrian_id, position_with_dims = entry
        #     x, y, z, length, width, height = position_with_dims
        #     position = (x, y, z)
        #     box = (length, width, height)
        #     processed_data.append({
        #         'Time': timestamp,
        #         'TruthID': pedestrian_id,
        #         'Position': position,
        #         'Box': box
        #     })
        for entry in flattened_data:
            timestamp, pedestrian_id, position_with_dims = entry

            # 判断是否为空帧
            if pedestrian_id is None or position_with_dims is None:
                # 空帧：直接把字段设为空列表 []
                processed_data.append(
                    {"Time": timestamp, "TruthID": [], "Position": [], "Box": []}
                )
            else:
                # 有车帧：安全解包
                x, y, z, length, width, height = position_with_dims
                processed_data.append(
                    {
                        "Time": timestamp,
                        "TruthID": pedestrian_id,
                        "Position": (x, y, z),
                        "Box": (length, width, height),
                    }
                )

        truths = np.array(processed_data, dtype=object)
        file_path = os.path.join(folder_name, "truths.mat")
        scipy.io.savemat(file_path, {'truths': truths})

        # 保存全部行人ground_truth
        ground_truth_file_path = os.path.join(town_folder, "pedestrian_ground_truth.mat")
        # 转换为MATLAB兼容格式
        # 转换为目标结构
        mat_data = []
        for pedestrian_id, trajectory in pedestrians_traj.items():
            # 创建结构化数组
            pedestrian_struct = np.zeros((1,), dtype=[
                ('pedestrianID', np.uint32),
                ('wrl_pos', 'O')  # 'O'表示Python对象
            ])

            # 填充数据 - 关键修正点
            pedestrian_struct[0]['pedestrianID'] = np.uint32(pedestrian_id)
            # 确保轨迹是二维数组
            trajectory_array = np.array(trajectory, dtype=np.float64)
            if trajectory_array.ndim == 1:
                trajectory_array = trajectory_array.reshape(-1, 3)
            pedestrian_struct[0]['wrl_pos'] = trajectory_array

            mat_data.append(pedestrian_struct)

        # 转换为MATLAB兼容的cell数组
        # 关键修正：使用np.empty而不是np.array
        cell_array = np.empty((1, len(mat_data)), dtype=object)
        for i, item in enumerate(mat_data):
            cell_array[0, i] = item

        # 保存为MAT文件
        scipy.io.savemat(ground_truth_file_path,
                         {'pedestrian_cells': cell_array},
                         format='5',
                         do_compression=True,
                         long_field_names=True)  # 确保MATLAB兼容性


        # 结束子进程
        input_queue.put(None)
        p.join()
    except Exception as e:
        print(f"Error occurred during execution: {e}")
    finally:
        # 无论是正常结束、异常还是 Ctrl+C，都销毁本脚本创建的 actor，
        # 避免残留车辆/行人影响下一次运行的场景
        destroy_actor(lidar, camera_dict, vehicles, sensor_queue, pedestrians)
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
        settings.synchronous_mode = False
        world.apply_settings(settings)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(' - Exited by user.')