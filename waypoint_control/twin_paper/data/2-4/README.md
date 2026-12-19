# Town05 Park Scenario — Figure Data and Plotting Script

This folder contains the metric data and script used to generate the
trajectory-level evaluation figure for the Town05 park scenario in Section 2.4.

## Files

```
├── plot_town05_results.py                  # 生成总组图 + 8 个独立子图（PDF/PNG）
├── requirements.txt                        # Python 依赖
├── README.md
└── data/
    ├── Town05_metrics_summary.csv          # 10 轮实验的轨迹级汇总指标
    ├── Town05_per_track_metrics.csv        # 每条确认轨迹的 ADE/FDE/覆盖率等
    └── Town05_matched_points.csv           # 全部匹配轨迹点的位置误差
```

## Run

```bash
pip install -r requirements.txt
python plot_town05_results.py
```

Outputs are written to `figures/`:
- `fig_all_town05.pdf` / `.png` (combined 8-panel figure)
- `fig01_trackade_fde` ~ `fig08_error_percentiles` (individual panels, PDF + PNG)

Tested with Python 3.11, NumPy 1.26, Matplotlib 3.10.

## Data Columns

### `data/Town05_metrics_summary.csv` (10 rows: seeds 2025–2034)

| Column | Meaning |
|---|---|
| `Seed` | Random seed of the run (2025–2034) |
| `TrackADE_m` | Mean of per-track ADE (m) |
| `TrackFDE_m` | Mean of per-track FDE (m) |
| `Coverage_pct` | Mean per-track coverage (%) |
| `MatchRate_pct` | Point-level match rate MR (%) |
| `TrackMatchRate_pct` | Track match rate TMR (%) |
| `ADE_m`, `FDE_m` | Point-level ADE/FDE (m) |
| `P50_m`, `P90_m`, `P95_m` | Matched-point error quantiles (m) |
| `MatchedPoints` | Number of matched trajectory points |
| `TotalPoints` | Total number of predicted trajectory points |
| `NumTracks` | Number of confirmed tracks |

### `data/Town05_per_track_metrics.csv` (560 rows)

One row per confirmed track; one track has no matched point and contains NaN.

Columns: `Seed`, `TrackID`, `TotalPoints`, `MatchedPoints`, `Coverage_pct`,
`ADE_m`, `FDE_m`.

### `data/Town05_matched_points.csv` (56,536 rows)

One row per matched trajectory point: `Seed`, `TrackID`, `Time` (s),
`Frame` (`round(Time*100)`), `Dist` (xy distance to matched ground-truth point, m).

## Experiment Setup

CARLA Town05 park scenario: 1 LiDAR, 6 cameras and 1 V2X device at the center
of a flat grassy area with 12 randomly moving pedestrians. Ten independent runs
(seeds 2025–2034) are evaluated, 500 frames (25 s) per run. Matching uses
one-to-one Hungarian assignment with a 2 m pedestrian distance threshold.
