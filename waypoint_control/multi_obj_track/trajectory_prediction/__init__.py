"""相邻路口未知区域在线轨迹预测。

模块划分：
    config           参数、路口中心与相邻路口拓扑
    corridor         走廊几何、弧长投影、按弧长采样
    quintic          五次多项式闭式解
    gap_predictor    两阶段预测（出口外推 / 到达锚定）
    online_linker    消失池与增量跨路口关联
    build_corridors  CARLA 走廊预生成（也可直线合成用于测试）
    mat_io           与 MATLAB 轨迹/结果文件的对接
"""

from .config import (
    ADJACENT_PAIRS,
    FRAME_DT,
    JUNCTION_CENTERS,
    PredictionConfig,
)
from .corridor import Corridor
from .gap_predictor import (
    ArrivalTrack,
    BoundaryState,
    ExitEvent,
    GapPrediction,
    GapPredictor,
)
from .map_config import MapConfig, available_towns, load_map
from .online_linker import MatchResult, OnlineJunctionLinker
from .rolling_gap import RollingGapManager
from .quintic import evaluate, solve_quintic

__all__ = [
    "ADJACENT_PAIRS",
    "FRAME_DT",
    "JUNCTION_CENTERS",
    "PredictionConfig",
    "Corridor",
    "BoundaryState",
    "ExitEvent",
    "ArrivalTrack",
    "GapPrediction",
    "GapPredictor",
    "MapConfig",
    "available_towns",
    "load_map",
    "MatchResult",
    "OnlineJunctionLinker",
    "RollingGapManager",
    "solve_quintic",
    "evaluate",
]
