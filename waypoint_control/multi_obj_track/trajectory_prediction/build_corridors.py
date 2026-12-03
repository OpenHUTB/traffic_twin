"""预生成并保存每个地图、每个相邻路口之间的走廊配置。

系统运行前执行一次，把 CARLA 地图里的车道中心线固化成 JSON；
在线预测/关联阶段只读 JSON，不连接 CARLA。

三种生成模式：
    topology ：用 CARLA 路网拓扑枚举 A 的出口车道到 B 的入口车道，
               再用 GlobalRoutePlanner 做图搜索。正式使用选这个。
    carla    ：保留的启发式沿车道追踪（waypoint.next），作为备用。
    straight ：两路口中心直线，仅用于单元测试。

用法：
    # 生成全部地图（会依次 load_world 切换地图）
    python3 -m trajectory_prediction.build_corridors \
        --all-towns --mode topology --out-dir trajectory_prediction/maps

    # 只生成某个地图
    python3 -m trajectory_prediction.build_corridors \
        --town baidutest2test --mode topology \
        --out-dir trajectory_prediction/maps

    # 地图短名与默认映射不一致时覆盖
    python3 -m trajectory_prediction.build_corridors \
        --town HutbCarlaCity --mode topology --map-name HutbCarlaCity

产物：
    maps/<town>/corridors.json   每条走廊的点列、限速、起止路口
    maps/<town>/meta.json        路口编号到 CARLA junction id 的映射及生成参数
"""

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import ADJACENT_PAIRS, JUNCTION_CENTERS
from .corridor import Corridor

# 城镇 -> CARLA 地图短名。若与实际不符，用 --map-name 覆盖
TOWN_MAP_NAMES: Dict[str, str] = {
    "Town10": "Town10HD_Opt",
    "Town01": "Town01",
    "HutbCarlaCity": "HutbCarlaCity",
    "baidutest2test": "baidutest2test",
}


# ----------------------------------------------------------------------
# 公共：保存 / 加载
# ----------------------------------------------------------------------
def save_corridors(path: str, corridors: Sequence[Corridor]) -> None:
    payload = [c.to_dict() for c in corridors]
    Path(path).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_corridors(path: str) -> List[Corridor]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Corridor.from_dict(item) for item in payload]


def save_map_config(
    out_dir: str,
    town: str,
    corridors: Sequence[Corridor],
    meta: Dict,
) -> Path:
    town_dir = Path(out_dir) / town
    town_dir.mkdir(parents=True, exist_ok=True)
    save_corridors(str(town_dir / "corridors.json"), corridors)
    (town_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return town_dir


# ----------------------------------------------------------------------
# 模式一：直线合成（测试）
# ----------------------------------------------------------------------
def build_straight(
    town: str,
    num_points: int = 201,
    base_z: float = 0.0,
    speed_limit: float = 13.9,
) -> List[Corridor]:
    centers = JUNCTION_CENTERS[town]
    corridors: List[Corridor] = []
    for from_j, to_j in ADJACENT_PAIRS[town]:
        a = np.array(
            [centers[from_j][0], centers[from_j][1], base_z], dtype=float
        )
        b = np.array(
            [centers[to_j][0], centers[to_j][1], base_z], dtype=float
        )
        t = np.linspace(0.0, 1.0, num_points)[:, None]
        points = a[None, :] + t * (b - a)[None, :]
        corridors.append(
            Corridor(
                corridor_id=f"j{from_j}_j{to_j}",
                from_junction=from_j,
                to_junction=to_j,
                points=points,
                speed_limit=speed_limit,
            )
        )
    return corridors


# ----------------------------------------------------------------------
# 模式二：拓扑枚举 + GlobalRoutePlanner
# ----------------------------------------------------------------------
def _load_global_route_planner():
    nav_dir = Path(__file__).resolve().parents[1] / "navigation"
    if str(nav_dir) not in sys.path:
        sys.path.insert(0, str(nav_dir))
    from global_route_planner import GlobalRoutePlanner  # noqa: WPS433

    return GlobalRoutePlanner


def _load_robust_planner():
    """返回一个对空 next() 更健壮的规划器子类。

    原 global_route_planner.py 的 _build_topology 直接取
    wp1.next(resolution)[0]，某些地图（如 HutbCarlaCity）存在没有
    后继的 lane 段，会抛 IndexError。子类化只覆盖这一个方法，
    不修改原文件。
    """
    base = _load_global_route_planner()

    class RobustGlobalRoutePlanner(base):
        def _build_topology(self):
            self._topology = []
            for segment in self._wmap.get_topology():
                wp1, wp2 = segment[0], segment[1]
                l1, l2 = wp1.transform.location, wp2.transform.location
                x1, y1, z1, x2, y2, z2 = np.round(
                    [l1.x, l1.y, l1.z, l2.x, l2.y, l2.z], 0
                )
                seg = {
                    "entry": wp1,
                    "exit": wp2,
                    "entryxyz": (x1, y1, z1),
                    "exitxyz": (x2, y2, z2),
                    "path": [],
                }
                endloc = wp2.transform.location
                next_ws = wp1.next(self._sampling_resolution)
                if not next_ws:
                    continue
                if wp1.transform.location.distance(endloc) > self._sampling_resolution:
                    w = next_ws[0]
                    iteration = 0
                    while (
                        w.transform.location.distance(endloc)
                        > self._sampling_resolution
                    ):
                        seg["path"].append(w)
                        next_ws = w.next(self._sampling_resolution)
                        if not next_ws or iteration > 100:
                            break
                        w = next_ws[0]
                        iteration += 1
                else:
                    seg["path"].append(next_ws[0])
                self._topology.append(seg)

    return RobustGlobalRoutePlanner


def _junction_centers_from_topology(topology) -> Dict[int, np.ndarray]:
    points: Dict[int, List[Tuple[float, float]]] = {}
    for entry, exit_wp in topology:
        for wp in (entry, exit_wp):
            if not wp.is_junction:
                continue
            junction = wp.get_junction()
            if junction is None:
                continue
            loc = wp.transform.location
            points.setdefault(junction.id, []).append((loc.x, loc.y))
    return {
        jid: np.asarray(values, dtype=float).mean(axis=0)
        for jid, values in points.items()
    }


def _map_junction_ids(
    topology, town: str
) -> Tuple[Dict[int, Tuple[Optional[int], float]], Dict[int, np.ndarray]]:
    """把配置里的 1~5 编号映射到 CARLA 的 junction id。

    用所有 junction waypoint 的中心与配置中心做最近邻匹配。返回
    {编号: (junction_id, 匹配距离)}，匹配距离用于人工核对。
    """
    carla_centers = _junction_centers_from_topology(topology)
    result: Dict[int, Tuple[Optional[int], float]] = {}
    for number, (cx, cy) in JUNCTION_CENTERS[town].items():
        if not carla_centers:
            result[number] = (None, float("inf"))
            continue
        target = np.array([cx, cy], dtype=float)
        best_id = None
        best_dist = float("inf")
        for jid, center in carla_centers.items():
            dist = float(np.linalg.norm(center - target))
            if dist < best_dist:
                best_id, best_dist = jid, dist
        result[number] = (best_id, best_dist)
    return result, carla_centers


def _junction_exit_lanes(topology, junction_id: int):
    """A 的出口车道：起点在 junction 内、终点在 junction 外的 lane。"""
    lanes = []
    for entry, exit_wp in topology:
        if not entry.is_junction or exit_wp.is_junction:
            continue
        junction = entry.get_junction()
        if junction is not None and junction.id == junction_id:
            lanes.append(exit_wp)
    return lanes


def _junction_entry_lanes(topology, junction_id: int):
    """B 的入口车道：起点在 junction 外、终点在 junction 内的 lane。

    注意返回的是 junction 内的端点 exit_wp，而不是 lane 起点 entry。
    短间距路口对中，入口 lane 的起点可能就在 A 出口附近，用 entry 会
    把路径截断成十几米。
    """
    lanes = []
    for entry, exit_wp in topology:
        if entry.is_junction or not exit_wp.is_junction:
            continue
        junction = exit_wp.get_junction()
        if junction is not None and junction.id == junction_id:
            lanes.append(exit_wp)
    return lanes


def _forward_xy(waypoint) -> np.ndarray:
    fwd = waypoint.transform.get_forward_vector()
    vec = np.array([fwd.x, fwd.y], dtype=float)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 1e-9 else vec


def _route_points(
    planner, origin, destination, min_spacing: float = 0.5
) -> Optional[Tuple[np.ndarray, Sequence]]:
    try:
        route = planner._trace_route(origin, destination)
    except Exception:
        return None
    if not route or len(route) < 2:
        return None

    points: List[np.ndarray] = []
    for wp in route:
        loc = wp.transform.location
        point = np.array([loc.x, loc.y, loc.z], dtype=float)
        if not points or np.linalg.norm(point[:2] - points[-1][:2]) > min_spacing:
            points.append(point)
    if len(points) < 2:
        return None
    return np.asarray(points, dtype=float), route


def _path_length(points: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))


def _median_speed_limit(route) -> float:
    speeds = []
    for wp in route:
        try:
            value = float(wp.get_speed_limit())
        except Exception:
            continue
        if value > 0.0:
            speeds.append(value)
    if not speeds:
        return 13.9
    return max(float(np.median(speeds)) / 3.6, 1.0)


def build_from_topology(
    town: str,
    wmap,
    sampling_resolution: float = 2.0,
    max_detour_ratio: float = 3.0,
    min_length: float = 10.0,
    max_entry_candidates: int = 4,
) -> Tuple[List[Corridor], Dict]:
    """枚举 A 的出口车道 -> B 的入口车道，生成多条候选走廊。"""
    PlannerClass = _load_robust_planner()
    topology = wmap.get_topology()
    junction_map, carla_centers = _map_junction_ids(topology, town)
    planner = PlannerClass(wmap, sampling_resolution)

    corridors: List[Corridor] = []
    for from_j, to_j in ADJACENT_PAIRS[town]:
        a_id, a_dist = junction_map[from_j]
        b_id, b_dist = junction_map[to_j]
        if a_id is None or b_id is None:
            print(f"[跳过] j{from_j}->j{to_j}: junction id 未匹配")
            continue
        if a_dist > 60.0 or b_dist > 60.0:
            print(
                f"[警告] j{from_j}->j{to_j}: 配置中心与 CARLA junction "
                f"相距 {a_dist:.1f}/{b_dist:.1f} m，请核对坐标"
            )

        a_xy = np.asarray(JUNCTION_CENTERS[town][from_j], dtype=float)
        b_xy = np.asarray(JUNCTION_CENTERS[town][to_j], dtype=float)
        direction = b_xy - a_xy
        direction /= max(np.linalg.norm(direction), 1e-9)
        straight_distance = float(np.linalg.norm(b_xy - a_xy))

        exit_lanes = _junction_exit_lanes(topology, a_id)
        entry_lanes = _junction_entry_lanes(topology, b_id)
        if not exit_lanes or not entry_lanes:
            print(f"[跳过] j{from_j}->j{to_j}: 出口/入口车道为空")
            continue

        used_lanes = set()
        for exit_wp in exit_lanes:
            lane_key = (
                exit_wp.road_id,
                exit_wp.section_id,
                exit_wp.lane_id,
            )
            if lane_key in used_lanes:
                continue
            # 只保留朝 B 方向驶出的车道
            if float(_forward_xy(exit_wp) @ direction) < 0.5:
                continue

            # 入口车道按离出口车道的直线距离排序，只搜索最近的几个
            origin = exit_wp.transform.location
            entry_lanes_sorted = sorted(
                entry_lanes,
                key=lambda wp: float(
                    np.linalg.norm(
                        np.array(
                            [
                                wp.transform.location.x
                                - origin.x,
                                wp.transform.location.y
                                - origin.y,
                            ]
                        )
                    )
                ),
            )[: max_entry_candidates]

            best = None
            for entry_wp in entry_lanes_sorted:
                routed = _route_points(
                    planner, origin, entry_wp.transform.location
                )
                if routed is None:
                    continue
                points, route = routed
                length = _path_length(points)
                if length < min_length:
                    continue
                if length > max_detour_ratio * max(straight_distance, min_length):
                    continue
                if best is None or length < best[0]:
                    best = (length, points, route)

            if best is None:
                continue
            used_lanes.add(lane_key)
            length, points, route = best

            # 把走廊两端延伸到 A/B 路口中心，覆盖目标离开/进入路口时的位置。
            # 否则目标还在路口内时投影残差过大，在线门控会误判。
            a_center = np.array([a_xy[0], a_xy[1], points[0, 2]])
            b_center = np.array([b_xy[0], b_xy[1], points[-1, 2]])
            points = np.vstack([a_center, points, b_center])
            length = _path_length(points)

            corridor_id = (
                f"j{from_j}_j{to_j}"
                f"_r{exit_wp.road_id}_s{exit_wp.section_id}_l{exit_wp.lane_id}"
            )
            corridors.append(
                Corridor(
                    corridor_id=corridor_id,
                    from_junction=from_j,
                    to_junction=to_j,
                    points=points,
                    speed_limit=_median_speed_limit(route),
                )
            )
            print(
                f"[生成] {corridor_id}: {len(points)} 点, "
                f"{length:.1f} m, 限速 {corridors[-1].speed_limit:.1f} m/s"
            )

    meta = {
        "town": town,
        "carla_map": str(wmap.name),
        "mode": "topology",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sampling_resolution": float(sampling_resolution),
        "max_detour_ratio": float(max_detour_ratio),
        "junction_map": {
            str(number): {
                "junction_id": int(jid) if jid is not None else None,
                "match_distance": float(dist),
                "center_xy": list(JUNCTION_CENTERS[town][number]),
            }
            for number, (jid, dist) in junction_map.items()
        },
        "carla_junction_centers": {
            str(jid): center.tolist()
            for jid, center in carla_centers.items()
        },
        "num_corridors": len(corridors),
    }
    return corridors, meta


# ----------------------------------------------------------------------
# 模式三：沿车道启发式追踪（备用）
# ----------------------------------------------------------------------
def _xy(location) -> np.ndarray:
    return np.array([location.x, location.y], dtype=float)


def _location(xy: np.ndarray):
    import carla

    return carla.Location(x=float(xy[0]), y=float(xy[1]), z=0.0)


def _find_departure(map_obj, a_xy: np.ndarray, b_xy: np.ndarray):
    direction = b_xy - a_xy
    direction /= max(np.linalg.norm(direction), 1e-9)

    for radius in (20.0, 30.0, 40.0, 50.0, 60.0, 80.0):
        for angle_deg in (0, 10, -10, 20, -20, 30, -30, 45, -45):
            angle = math.radians(angle_deg)
            rot = np.array(
                [
                    [math.cos(angle), -math.sin(angle)],
                    [math.sin(angle), math.cos(angle)],
                ]
            )
            probe = a_xy + rot @ direction * radius
            wp = map_obj.get_waypoint(
                _location(probe), project_to_road=True
            )
            if wp is None or wp.is_junction:
                continue
            forward = _forward_xy(wp)
            if float(forward @ direction) < 0.7:
                continue
            offset = _xy(wp.transform.location) - a_xy
            if float(offset @ direction) <= 0.0:
                continue
            return wp
    return None


def _trace_to_target(
    wmap,
    departure,
    target_xy: np.ndarray,
    step: float,
    entry_radius: float,
    max_steps: int,
) -> Optional[np.ndarray]:
    points: List[np.ndarray] = [_xy(departure.transform.location)]
    wp = departure
    prev_dist = float(np.linalg.norm(_xy(wp.transform.location) - target_xy))

    for _ in range(max_steps):
        candidates: Sequence = wp.next(step)
        if not candidates:
            return None
        best = min(
            candidates,
            key=lambda w: float(
                np.linalg.norm(_xy(w.transform.location) - target_xy)
            ),
        )
        dist = float(
            np.linalg.norm(_xy(best.transform.location) - target_xy)
        )
        if dist >= prev_dist - 1e-3:
            break
        wp = best
        points.append(_xy(wp.transform.location))
        prev_dist = dist
        if dist < entry_radius:
            break

    if len(points) < 2:
        return None
    return np.asarray(points, dtype=float)


def build_from_carla(
    town: str,
    host: str = "127.0.0.1",
    port: int = 2000,
    step: float = 2.0,
    entry_radius: float = 25.0,
    max_steps: int = 3000,
    fallback_straight: bool = True,
) -> List[Corridor]:
    """兼容旧版：连接 CARLA 后按 waypoint.next 追踪。"""
    client = _connect(host, port)
    wmap = client.get_world().get_map()
    print(f"[CARLA] 当前地图: {wmap.name}")

    centers = JUNCTION_CENTERS[town]
    corridors: List[Corridor] = []
    straight_fallback = {
        f"j{c.from_junction}_j{c.to_junction}": c
        for c in build_straight(town)
    }

    for from_j, to_j in ADJACENT_PAIRS[town]:
        a_xy = np.array(centers[from_j], dtype=float)
        b_xy = np.array(centers[to_j], dtype=float)
        cid = f"j{from_j}_j{to_j}"

        departure = _find_departure(wmap, a_xy, b_xy)
        points = None
        if departure is not None:
            points = _trace_to_target(
                wmap, departure, b_xy, step, entry_radius, max_steps
            )
        if points is None:
            if not fallback_straight:
                print(f"[跳过] {cid}: 未能沿车道追踪")
                continue
            print(f"[回退] {cid}: 使用直线走廊")
            corridors.append(straight_fallback[cid])
            continue

        speed = float(departure.get_speed_limit() or 50.0)
        speed_limit = max(speed / 3.6, 1.0)
        z = float(departure.transform.location.z)
        points3 = np.column_stack([points, np.full(len(points), z)])
        corridors.append(
            Corridor(
                corridor_id=cid,
                from_junction=from_j,
                to_junction=to_j,
                points=points3,
                speed_limit=speed_limit,
            )
        )
    return corridors


# ----------------------------------------------------------------------
# 连接与地图切换
# ----------------------------------------------------------------------
def _connect(host: str, port: int):
    import carla

    client = carla.Client(host, port)
    client.set_timeout(60.0)
    return client


def _resolve_map_name(client, map_name: str) -> Optional[str]:
    short = map_name.rsplit("/", 1)[-1]
    available = {}
    for full in client.get_available_maps():
        available[full.rsplit("/", 1)[-1]] = full
    if short in available:
        return available[short]
    return None


def _print_available_maps(client) -> None:
    maps = [m.rsplit("/", 1)[-1] for m in client.get_available_maps()]
    print("可用地图:", ", ".join(sorted(maps)))


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def _build_one(
    town: str,
    mode: str,
    client,
    map_name: str,
    out_dir: str,
    args,
) -> None:
    if mode != "straight":
        resolved = _resolve_map_name(client, map_name)
        if resolved is None:
            print(f"[跳过] {town}: 地图 {map_name} 不存在")
            _print_available_maps(client)
            return
        print(f"[加载] {town} -> {resolved}")
        client.load_world(resolved)
        wmap = client.get_world().get_map()
    else:
        wmap = None

    if mode == "straight":
        corridors = build_straight(town)
        meta = {
            "town": town,
            "carla_map": None,
            "mode": "straight",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "num_corridors": len(corridors),
            "warning": "直线合成仅用于测试，不能用于正式预测",
        }
    elif mode == "topology":
        corridors, meta = build_from_topology(
            town,
            wmap,
            sampling_resolution=args.sampling_resolution,
            max_detour_ratio=args.max_detour_ratio,
        )
    else:
        corridors = build_from_carla(
            town, args.host, args.port, args.step, args.entry_radius
        )
        meta = {
            "town": town,
            "carla_map": str(wmap.name) if wmap is not None else None,
            "mode": "carla",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "num_corridors": len(corridors),
        }

    town_dir = save_map_config(out_dir, town, corridors, meta)
    print(f"[保存] {len(corridors)} 条走廊 -> {town_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="预生成路口间走廊配置")
    parser.add_argument(
        "--town", choices=sorted(JUNCTION_CENTERS.keys()), help="单个地图"
    )
    parser.add_argument(
        "--all-towns", action="store_true", help="依次处理全部配置地图"
    )
    parser.add_argument(
        "--mode",
        choices=("topology", "carla", "straight"),
        default="topology",
        help="topology=拓扑图搜索（推荐），carla=沿车道追踪，straight=直线测试",
    )
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent / "maps"),
        help="输出根目录，默认 trajectory_prediction/maps",
    )
    parser.add_argument(
        "--map-name",
        default=None,
        help="覆盖默认的 CARLA 地图短名（单地图模式）",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--sampling-resolution", type=float, default=2.0)
    parser.add_argument("--max-detour-ratio", type=float, default=3.0)
    parser.add_argument("--step", type=float, default=2.0)
    parser.add_argument("--entry-radius", type=float, default=25.0)
    args = parser.parse_args()

    if not args.all_towns and not args.town:
        parser.error("请指定 --town 或 --all-towns")

    if args.mode == "straight":
        towns = (
            sorted(JUNCTION_CENTERS)
            if args.all_towns
            else [args.town]
        )
        for town in towns:
            _build_one(town, "straight", None, "", args.out_dir, args)
        return

    client = _connect(args.host, args.port)
    print(f"[CARLA] 已连接 {args.host}:{args.port}")

    if args.all_towns:
        for town in sorted(JUNCTION_CENTERS):
            map_name = TOWN_MAP_NAMES.get(town, town)
            try:
                _build_one(town, args.mode, client, map_name, args.out_dir, args)
            except Exception as exc:  # 单个地图失败不影响其他地图
                print(f"[失败] {town}: {type(exc).__name__}: {exc}")
    else:
        map_name = args.map_name or TOWN_MAP_NAMES.get(args.town, args.town)
        _build_one(
            args.town, args.mode, client, map_name, args.out_dir, args
        )


if __name__ == "__main__":
    main()
