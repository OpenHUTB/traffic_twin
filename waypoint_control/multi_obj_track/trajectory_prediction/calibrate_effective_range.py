"""用历史采集数据标定每个路口、每类目标的有效检测范围 R_eff。

标定结果写入 maps/<town>/effective_ranges.json，multiObjectTracking.m
运行时直接读取，不再用当前数据段的轨迹统计，避免把未来轨迹点用于
出口判定。

运行：
    python3 -m trajectory_prediction.calibrate_effective_range
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

try:  # 包内导入
    from .config import JUNCTION_CENTERS
    from .mat_io import load_tracks
except ImportError:  # 直接运行
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from trajectory_prediction.config import JUNCTION_CENTERS
    from trajectory_prediction.mat_io import load_tracks

# multi_obj_track 根目录与地图配置目录
ROOT = Path(__file__).resolve().parents[1]
MAPS_ROOT = Path(__file__).resolve().parent / "maps"

# 数据目录名 -> config.py 中的城镇键
TOWN_DIR_MAP = {
    "Town10HD_Opt": "Town10",
    "Town10": "Town10",
    "Town01": "Town01",
    "HutbCarlaCity": "HutbCarlaCity",
    "baidutest2test": "baidutest2test",
}

PERCENTILE = 95.0
MIN_RANGE = 20.0
DEFAULT = {"vehicle": 40.0, "person": 45.0}


def effective_range(tracks: List[Dict]) -> Optional[float]:
    if not tracks:
        return None
    distances = np.concatenate(
        [
            np.linalg.norm(np.asarray(t["Positions"])[:, :2], axis=1)
            for t in tracks
            if len(t["Positions"]) > 0
        ]
    )
    if distances.size == 0:
        return None
    return float(max(np.percentile(distances, PERCENTILE), MIN_RANGE))


def calibrate_town(town_dir: Path, town: str) -> Dict[str, Dict[str, float]]:
    result: Dict[str, Dict[str, float]] = {}
    for junc in sorted(JUNCTION_CENTERS[town]):
        tracks_dir = town_dir / f"test_data_junc{junc}" / "tracks"
        entry: Dict[str, float] = {}
        for kind, filename, var_name in (
            ("vehicle", "trackedVehicleData.mat", "vehicleTracks"),
            ("person", "trackedPersonData.mat", "personTracks"),
        ):
            path = tracks_dir / filename
            value = None
            if path.exists():
                value = effective_range(load_tracks(str(path), var_name))
            entry[kind] = DEFAULT[kind] if value is None else value
        result[f"junc{junc}"] = entry
    return result


def main() -> None:
    count = 0
    for town_dir in sorted(ROOT.iterdir()):
        if not town_dir.is_dir():
            continue
        town = TOWN_DIR_MAP.get(town_dir.name)
        if town is None or town not in JUNCTION_CENTERS:
            continue
        result = calibrate_town(town_dir, town)
        out_dir = MAPS_ROOT / town
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "effective_ranges.json"
        out_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"{town}: {json.dumps(result, ensure_ascii=False)}")
        count += 1
    print(f"已写入 {count} 个地图的 effective_ranges.json")


if __name__ == "__main__":
    main()
