# UAV Branch (Section 2.5) — Figure Data and Plotting Script

This folder contains the final metric data and plotting script used to generate
the 10-run UAV experiment figure (Figure 2-5) in Section 2.5 of the paper.

## Files

```
├── plot_uav_results.py              # 生成 6 张面板图 + 图 2-5 总组图（PDF/PNG）
├── requirements.txt                 # Python 依赖
├── README.md
├── data/
│   ├── uav_metrics_summary.csv      # 10 轮实验的最终指标
│   └── replay_errors.csv            # 10 轮每步复现跟踪误差
└── assets/
    └── flow_diagram.png             # 总组图 (a) 流程图（绘图所需图片素材）
```

## Run

```bash
pip install -r requirements.txt
python plot_uav_results.py
```

Outputs are written to `figures/`:

- `figures/fig_all_uav.pdf` / `.png`: combined 7-panel Figure 2-5
- `figures/panels/fig01_ade_strip.pdf` / `.png`
- `figures/panels/fig03_max_box.pdf` / `.png`
- `figures/panels/fig04_fde_dumbbell.pdf` / `.png`
- `figures/panels/fig07_observed_stack.pdf` / `.png`
- `figures/panels/fig08_2d_lollipop.pdf` / `.png`
- `figures/panels/fig09_replay_ecdf.pdf` / `.png`

Tested with Python 3.11, NumPy 1.26, Matplotlib 3.10, Pillow.

## Data

Ten independent UAV runs (`S01`–`S10`, seeds 1–10), each with 500 frames at
20 FPS (plus 20 static background frames). All runs produce one confirmed
track with 498 track records and zero ID switches.

### `data/uav_metrics_summary.csv` (10 rows)

| Column | Meaning |
|---|---|
| `run` | Run directory name (`sunny_seed01`–`sunny_seed10`) |
| `seed` | Random seed / run number (1–10) |
| `ade_m` | Average displacement error (m) |
| `fde_m` | Final displacement error (m) |
| `max_error_m` | Maximum position error (m) |
| `track_length` | Number of track records (498) |
| `observed_frames` | Frames with a valid LiDAR cluster |
| `image_center_mean_px` | Mean 2D box center error (px) |

### `data/replay_errors.csv` (4,980 rows = 10 runs × 498 steps)

| Column | Meaning |
|---|---|
| `Seed` | Random seed (1–10) |
| `Step` | Replay step index |
| `Timestamp` | Simulation timestamp (s) |
| `ErrTrack_m` | Replay track error in metres (plotted in mm) |

## Panels of Figure 2-5

- (a) Flowchart (`assets/flow_diagram.png`)
- (b) ADE per run (`fig01_ade_strip`)
- (c) Worst-case error across runs (`fig03_max_box`)
- (d) ADE vs FDE per run (`fig04_fde_dumbbell`)
- (e) LiDAR-observed vs coasted frames (`fig07_observed_stack`)
- (f) 2D box center error per run (`fig08_2d_lollipop`)
- (g) Replay error ECDF (`fig09_replay_ecdf`)
