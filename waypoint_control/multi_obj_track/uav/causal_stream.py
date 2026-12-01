"""因果帧流。

在线跟踪器只能通过这个迭代器逐帧取数。流不支持随机访问、不读取真值，
也不会预加载整段序列；`__iter__` 每产出一帧才读取当前帧的点云/图像路径。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

try:
    from . import config_uav as C
except ImportError:  # pragma: no cover
    import config_uav as C  # type: ignore


@dataclass
class Frame:
    index: int
    timestamp: float
    sim_time: float
    lidar_path: str
    camera_path: Optional[str] = None
    points: Optional[np.ndarray] = None
    metadata: dict = field(default_factory=dict)

    def load_points(self) -> np.ndarray:
        if self.points is None:
            self.points = np.load(self.lidar_path, allow_pickle=False)
        return self.points


def _resolve(data_dir: Path, value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = data_dir / path
    return str(path)


def _iter_manifest(data_dir: Path) -> Iterator[dict]:
    manifest = data_dir / "frames.jsonl"
    with manifest.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _iter_lidar_files(data_dir: Path) -> Iterator[dict]:
    lidar_dir = data_dir / "lidar"
    if not lidar_dir.is_dir():
        lidar_dir = data_dir
    files = sorted(lidar_dir.glob("*.npy"), key=lambda p: int(p.stem)
                   if p.stem.isdigit() else p.name)
    for fallback_index, path in enumerate(files):
        try:
            index = int(path.stem)
        except ValueError:
            index = fallback_index
        camera = data_dir / "camera" / "front_camera" / f"{path.stem}.jpg"
        yield {
            "frame": index,
            "timestamp": index / C.FPS,
            "sim_time": index / C.FPS,
            "lidar": str(path.relative_to(data_dir)),
            "camera": str(camera.relative_to(data_dir)) if camera.exists() else None,
        }


class CausalFrameStream:
    """按时间顺序逐帧提供数据；只暴露 `__iter__`，不提供未来帧访问。"""

    def __init__(self, data_dir: str | Path, max_frames: Optional[int] = None):
        self.data_dir = Path(data_dir)
        if not self.data_dir.is_dir():
            raise FileNotFoundError(f"数据目录不存在：{self.data_dir}")
        self.max_frames = max_frames
        self.manifest_path = self.data_dir / "frames.jsonl"
        if not self.manifest_path.exists() and not list(self.data_dir.glob("lidar/*.npy")):
            raise FileNotFoundError(
                f"{self.data_dir} 中既没有 frames.jsonl，也没有 lidar/*.npy"
            )

    def _entries(self):
        if self.manifest_path.exists():
            yield from _iter_manifest(self.data_dir)
        else:
            yield from _iter_lidar_files(self.data_dir)

    def __iter__(self) -> Iterator[Frame]:
        count = 0
        for entry in self._entries():
            if self.max_frames is not None and count >= self.max_frames:
                break
            lidar_path = entry.get("lidar")
            if lidar_path is None:
                continue
            resolved_lidar = _resolve(self.data_dir, lidar_path)
            if resolved_lidar is None or not Path(resolved_lidar).exists():
                continue

            frame_index = int(entry.get("frame", count))
            timestamp = float(entry.get(
                "lidar_timestamp",
                entry.get("timestamp", entry.get("sim_time", frame_index / C.FPS)),
            ))
            sim_time = float(entry.get("sim_time", timestamp))
            camera_path = _resolve(self.data_dir, entry.get("camera"))

            yield Frame(
                index=frame_index,
                timestamp=timestamp,
                sim_time=sim_time,
                lidar_path=resolved_lidar,
                camera_path=camera_path,
                metadata={
                    "lidar_timestamp": entry.get("lidar_timestamp"),
                    "camera_timestamp": entry.get("camera_timestamp"),
                },
            )
            count += 1

    def __len__(self) -> int:
        # 只用于打印/进度；不参与在线算法。
        if self.max_frames is not None:
            return self.max_frames
        if self.manifest_path.exists():
            with self.manifest_path.open("r", encoding="utf-8") as f:
                return sum(1 for line in f if line.strip())
        return len(list(self.data_dir.glob("lidar/*.npy")))
