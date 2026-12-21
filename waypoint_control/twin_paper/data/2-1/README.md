# 4-Map Recollect Baseline (Section 2.1) — Figure Data and Plotting Script

This folder contains the metric data and plotting script used to generate
the trajectory-level evaluation figure (Figure 2-1) for Section 2.1 of the paper.

## Files

```
├── plot_fig2_1_results.py                  # 生成总组图 + 6 个独立子图（PDF/PNG）
├── requirements.txt                        # Python 依赖
├── README.md
└── data/
    └── recollect_metrics_summary.csv       # 4 图 × 10 轮的轨迹级汇总指标（40 行）
```

## Run

```bash
pip install -r requirements.txt
python plot_fig2_1_results.py
```

Outputs are written to `figures/`:
- `fig_all_trajectory.pdf` / `.png` (combined 6-panel figure)
- `fig01_overall_error` ~ `fig06_error_percentiles` (individual panels, PDF + PNG)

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

Single-intersection tracking is performed by the MATLAB JPDA pipeline, and final
tracks are converted to CARLA world coordinates. For Section 2.1, the complete
trajectory set of each map/round contains:

1. cross-junction matched complete trajectories (`A + predicted gap + B`) from
   the online replay module;
2. all unmatched junction-local tracks from the five intersections, each treated
   as an independent complete trajectory;
3. matched local A/B tracks are excluded from (2) to avoid double counting.

For Hutb and Zhongdian there are no cross-junction matches, so their complete
trajectory set is simply the union of the five intersection track sets.

Evaluation uses per-timestamp one-to-one Hungarian matching against the
full-map ground truth (vehicle threshold 3 m, pedestrian threshold 2 m,
maximum time difference 0.1 s).

## Data Columns

`data/recollect_metrics_summary.csv` has 40 rows (4 maps × 10 rounds).

| Column | Meaning |
|---|---|
| `round` | Round index (0–9) |
| `map` | Map data folder name |
| `local_tracks` | Number of junction-local tracks from all 5 intersections |
| `cross_matched_tracks` | Number of complete cross-junction matched trajectories |
| `unmatched_local_tracks` | Number of unmatched junction-local tracks used as complete trajectories |
| `complete_tracks` | Total number of complete trajectories evaluated (`cross_matched_tracks + unmatched_local_tracks`) |
| `{all,vehicle,person}_ADE_m` | Point-level ADE (m) |
| `{all,vehicle,person}_FDE_m` | Point-level FDE (m) |
| `{all,vehicle,person}_TrackADE_m` | Mean of per-track ADE (m) |
| `{all,vehicle,person}_TrackFDE_m` | Mean of per-track FDE (m) |
| `{all,vehicle,person}_MatchRate_pct` | Point-level match rate (%) |
| `{all,vehicle,person}_Coverage_pct` | Mean per-track coverage (%) |
| `{all,vehicle,person}_TrackMatchRate_pct` | TMR: fraction of matched tracks with coverage ≥ 80% (%) |
| `{all,vehicle,person}_P50_m` | 50th percentile of matched-point error (m) |
| `{all,vehicle,person}_P90_m` | 90th percentile of matched-point error (m) |
| `{all,vehicle,person}_P95_m` | 95th percentile of matched-point error (m) |

All percentage columns are expressed in 0–100 (not 0–1).

## Panels of Figure 2-1

- (a) Overall trajectory error: ADE and FDE grouped bars (mean ± SD over 10 rounds).
- (b) Trajectory completeness: MatchRate, Coverage and TMR dot-error plot.
- (c) Track-ADE by category: vehicle vs person line plot with error bars.
- (d) MatchRate by category: vehicle vs person paired dot plot with error bars.
- (e) Per-round Track-ADE vs MatchRate scatter plot (10 rounds per map; large marker = mean).
- (f) Error percentiles: P50/P90/P95 range plot of matched-point error.

## Data Source

The summary data were derived from the full per-round evaluation results under
`coherent_baseline_pipeline/results/all_complete_recollect/`:

- `all_complete_per_round.csv`
- `all_complete_counts.csv`

The trajectory construction and evaluation scripts are in
`coherent_baseline_pipeline/python/eval_all_complete_trajectories.py`.
