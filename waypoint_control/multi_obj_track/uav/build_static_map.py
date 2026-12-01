"""从采集前的无无人机静态扫描构建静态体素图。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

try:
    from . import config_uav as C
    from .io_utils import ensure_dir, load_sensor_meta
    from .preprocess import StaticMap
except ImportError:  # pragma: no cover
    import config_uav as C  # type: ignore
    from io_utils import ensure_dir, load_sensor_meta  # type: ignore
    from preprocess import StaticMap  # type: ignore


def main() -> int:
    parser = argparse.ArgumentParser(description="构建无人机静态体素图")
    parser.add_argument("--data-dir", default=str(C.DATA_DIR))
    parser.add_argument("--output", default=None)
    parser.add_argument("--voxel-size", type=float, default=C.STATIC_MAP_VOXEL_SIZE)
    parser.add_argument("--min-occupancy", type=float,
                        default=C.STATIC_MAP_MIN_OCCUPANCY)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    meta = load_sensor_meta(data_dir)
    scan_dir = data_dir / "static" / "lidar"
    if not scan_dir.is_dir():
        raise FileNotFoundError(f"找不到静态扫描目录：{scan_dir}")
    matrix = np.asarray(meta.get("lidar", {}).get("to_world", np.eye(4)),
                        dtype=np.float64)
    static_map = StaticMap.from_scan_dir(
        scan_dir, matrix,
        voxel_size=args.voxel_size,
        min_occupancy=args.min_occupancy,
    )
    output = Path(args.output) if args.output else data_dir / "static_map.npz"
    ensure_dir(output.parent)
    static_map.save(output)
    print(f"[static] {scan_dir} -> {output}，"
          f"{static_map.keys.shape[0]} 个体素（{static_map.n_frames} 帧）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
