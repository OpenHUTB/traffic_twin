"""系统运行时加载预生成的地图走廊配置。

预配置阶段（离线、只需一次）：
    python3 -m trajectory_prediction.build_corridors \
        --all-towns --mode topology --out-dir trajectory_prediction/maps

运行阶段（在线）：
    from trajectory_prediction.map_config import load_map
    mapa = load_map("baidutest2test")
    corridors = mapa.corridors          # {corridor_id: Corridor}
    pairs = mapa.adjacent_pairs()       # 从走廊自动推导，不依赖手工配置

本模块只依赖 corridor.py 和标准库，不导入 carla。
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from .corridor import Corridor

# 默认地图配置根目录：trajectory_prediction/maps
MAPS_ROOT = Path(__file__).resolve().parent / "maps"


@dataclass
class MapConfig:
    town: str
    corridors: Dict[str, Corridor]
    meta: Dict = field(default_factory=dict)
    effective_ranges: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def effective_range(self, junction: int, category: str) -> float:
        """返回路口对某类目标的历史标定有效检测范围（米）。"""
        text = str(category).lower()
        kind = "person" if any(
            key in text for key in ("person", "pedestrian", "ped")
        ) else "vehicle"
        entry = self.effective_ranges.get(f"junc{junction}", {})
        return float(entry.get(kind, 40.0))

    def get(self, corridor_id: str) -> Corridor:
        return self.corridors[corridor_id]

    def corridors_from(self, junction: int) -> List[Corridor]:
        return [
            c for c in self.corridors.values()
            if c.from_junction == junction
        ]

    def corridors_to(self, junction: int) -> List[Corridor]:
        return [
            c for c in self.corridors.values()
            if c.to_junction == junction
        ]

    def corridors_between(
        self, from_junction: int, to_junction: int
    ) -> List[Corridor]:
        return [
            c for c in self.corridors.values()
            if c.from_junction == from_junction
            and c.to_junction == to_junction
        ]

    def adjacent_pairs(self) -> List[Tuple[int, int]]:
        """从实际生成的走廊推导相邻路口对，换地图时无需手改配置。"""
        return sorted(
            {
                (c.from_junction, c.to_junction)
                for c in self.corridors.values()
            }
        )


def available_towns(maps_root: Path = MAPS_ROOT) -> List[str]:
    root = Path(maps_root)
    if not root.is_dir():
        return []
    return sorted(
        path.name
        for path in root.iterdir()
        if path.is_dir() and (path / "corridors.json").exists()
    )


def load_map(town: str, maps_root: Path = MAPS_ROOT) -> MapConfig:
    town_dir = Path(maps_root) / town
    corridor_path = town_dir / "corridors.json"
    if not corridor_path.exists():
        raise FileNotFoundError(
            f"地图 {town} 尚未预生成走廊：{corridor_path}\n"
            "请先运行 build_corridors.py"
        )

    payload = json.loads(corridor_path.read_text(encoding="utf-8"))
    corridors = {
        item["corridor_id"]: Corridor.from_dict(item)
        for item in payload
    }

    meta_path = town_dir / "meta.json"
    meta = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    range_path = town_dir / "effective_ranges.json"
    effective_ranges = {}
    if range_path.exists():
        effective_ranges = json.loads(
            range_path.read_text(encoding="utf-8")
        )

    return MapConfig(
        town=town,
        corridors=corridors,
        meta=meta,
        effective_ranges=effective_ranges,
    )
