# 4-Map Recollect Baseline (Section 2.2) — Figure Data and Plotting Script

This folder contains the metric data and plotting script used to generate
the intra-intersection tracking evaluation figure (Figure 2-2) for Section 2.2.

## Files

```
├── plot_fig2_2_results.py                  # 生成总组图 + 8 个独立子图（PDF/PNG）
├── requirements.txt                        # Python 依赖
├── README.md
└── data/
    └── recollect_tracking_metrics_summary.csv  # 4 图 × 10 轮 × 5 路口 = 200 行
```

## Run

```bash
pip install -r requirements.txt
python plot_fig2_2_results.py
```

Outputs are written to `figures/`:
- `fig_all_tracking.pdf` / `.png` (combined 8-panel figure)
- `fig01_tracking_metrics` ~ `fig08_tp_histogram` (individual panels, PDF + PNG)

Tested with Python 3.11.13, NumPy 1.26.4, Matplotlib 3.10.0.

## Experiment Setup

Four maps are evaluated on the recollected same-scene baseline:

| Figure label | Data folder |
|---|---|
| `Town01` | `Town01` |
| `Town10` | `Town10HD_Opt` |
| `Hutb` | `HutbCarlaCity` |
| `Zhongdian` | `baidutest2test` |

Each map has 5 intersections and 10 rounds (`round_00`–`round_09`, random seeds
4000–4009), with 500 frames per round at 20 Hz (25 s). All five intersections of
the same map in the same round share the same global traffic scene (same seed).

Single-intersection tracking is performed independently by the MATLAB JPDA
pipeline for vehicles and pedestrians. Evaluation compares the final evaluation
tracks (`Evaluation/test_data_juncN_{vehicle,person}_trackedTracks.mat`) with
the intersection ground truth (`vehicle_data/truths.mat`,
`pedestrian_data/truths.mat`) on the xy plane (z set to 0).

Tracking metrics follow the project's `tf/trackCLEARMetrics.m` and
`Evaluation/evaluateHOTA.m` definitions:

- Euclidean similarity: `max(0, 1 - distance / 2.0)`, threshold 0.5;
- per-timestamp Hungarian matching with previous-frame match preservation;
- timestamps are the union of truth and track timestamps;
- HOTA is evaluated over alpha = 0.05:0.05:0.95 with
  `HOTA = mean(sqrt(DetA * AssA))`;
- CLEAR MOT: MOTA, MOTP, IDS, FN, FP, TP (from `evaluateCLEARMOT`) plus
  MT/PT/ML, Recall, Precision, False Track Rate (FTR), and Fragmentations
  (following `tf/trackCLEARMetrics.m`).

The recomputed MOTA/MOTP/IDS/FN/FP/TP values were checked against the original
MATLAB metric tables for all 200 junction-runs with 0 mismatches.

## Data Columns

`data/recollect_tracking_metrics_summary.csv` has 200 rows
(4 maps × 10 rounds × 5 intersections).

| Column | Meaning |
|---|---|
| `round` | Round index (0–9) |
| `map` | Map data folder name |
| `junction` | Intersection index (1–5) |
| `{veh,per}_MOTA_pct` | MOTA (%) |
| `{veh,per}_MOTP_pct` | MOTP (%) |
| `{veh,per}_HOTA_pct` | HOTA (%) |
| `{veh,per}_DetA_pct` | HOTA DetA (%) |
| `{veh,per}_AssA_pct` | HOTA AssA (%) |
| `{veh,per}_LocA_pct` | HOTA LocA (%) |
| `{veh,per}_MT_pct` | Mostly Tracked trajectory fraction (%) |
| `{veh,per}_PT_pct` | Partially Tracked trajectory fraction (%) |
| `{veh,per}_ML_pct` | Mostly Lost trajectory fraction (%) |
| `{veh,per}_Recall_pct` | Recall (%) |
| `{veh,per}_Precision_pct` | Precision (%) |
| `{veh,per}_FTR` | False Track Rate: false positives per timestep |
| `{veh,per}_IDS` | Number of ID switches |
| `{veh,per}_Fragmentations` | Number of trajectory fragmentations |
| `{veh,per}_FN` | Number of false negatives |
| `{veh,per}_FP` | Number of false positives |
| `{veh,per}_TP` | Number of true positives |

Notes:
- `veh` = vehicle, `per` = person.
- All `_pct` columns are percentages in 0–100; `FTR` is a per-frame rate, not
  a percentage.
- One person row (round 3, `baidutest2test`, junction 1) has no person metrics
  and is left blank; the plotting script ignores missing values when computing
  means/standard deviations.

## Panels of Figure 2-2

- (a) Tracking metrics: MOTA, MOTP, HOTA combined in one multi-metric line chart
  (Vehicle dark blue, Person mid blue; line style/marker distinguishes metrics).
- (b) HOTA components: DetA / AssA / LocA numeric heatmap for Vehicle/Person × four maps.
- (c) MT / PT / ML: 100% stacked horizontal bars, one Vehicle and one Person bar per map.
- (d) FP and FN: dual-axis mixed chart, bars = FP (left axis), lines = FN (right axis).
- (e) Recall and Precision: horizontal dot-error plot (Vehicle/Person in the same plot).
- (f) False track rate: grouped bars for Vehicle and Person per map.
- (g) ID switches and Fragmentations: dual-axis mixed chart, bars = IDS, lines = Fragmentations.
- (h) TP distribution: overlapping histogram of true positives per junction-run.

## Data Source

The summary data were derived from the full per-junction evaluation results under
`coherent_baseline_pipeline/results/`:

- `recollect_single_junction_extended_summary.csv`
- `recollect_single_junction_summary.csv` (original CLEAR/HOTA subset)

The extended CLEAR metrics were computed from the original junction evaluation
tracks and truths by
`coherent_baseline_pipeline/python/compute_clear_extended_metrics.py`.
