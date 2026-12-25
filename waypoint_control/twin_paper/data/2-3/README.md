# 论文 2.3 节三类消融九张独立子图：数据与绘图代码汇总

本目录汇总 2.3 节三类消融（模块消融、系统环境消融、物理环境消融）使用的绘图数据与九张独立子图的绘图代码。

**不包含总图 `all.pdf` 的排版/拼接代码**；总图由用户手工排版，本目录只生成 a–i 各独立子图。

## 目录结构

```text
fig2_3_ablation_figure_release/
├── data/
│   ├── module_ablation_metrics.csv
│   ├── system_environment_ablation_metrics.csv
│   └── weather_physical_ablation_metrics.csv
├── plot_fig2_3_subfigures.py
├── requirements.txt
├── README.md
└── figures/                   # 运行脚本后生成的 9 张独立图（PDF + PNG）
```

## 子图与面板对应

### 模块消融（ReID 特征变体，图 3 a–c）
- `fig01_module_trajectory_accuracy` → panel a（Track-ADE vs Track-FDE 散点图）
- `fig02_module_trajectory_completeness` → panel b（MatchRate/Coverage 横向点图）
- `fig03_module_trajectory_tail_error` → panel c（P90→P95 范围图）

数据：`data/module_ablation_metrics.csv`  
来源：`ablation_pipeline/results/reid_ablation/reid_summary.csv`  
口径：`category=all`、`zone=overall`；Town01 + Town10HD_Opt；round 0–2；ReID 跨路口匹配完整轨迹；指标为 3 轮均值 ± 标准差。

### 系统环境消融（图 3 d–f）
- `fig01_system_trajectory_accuracy` → panel d（相对基线精度变化棒棒糖图）
- `fig02_system_trajectory_completeness` → panel e（MatchRate/Coverage 横向点图）
- `fig03_system_trajectory_tail_error` → panel f（P90 vs P95 散点图）

数据：`data/system_environment_ablation_metrics.csv`  
来源：`ablation_pipeline/results/ablation_trajectory_summary.csv`  
口径：`category=all`、`zone=overall`；Town01 + HutbCarlaCity；round 0–2；all-complete 完整轨迹；指标为 3 轮均值 ± 标准差。  
说明：`lidar_only` 与 `camera_off_6` 结果一致，图中只保留 `camera_off_6`，避免重复。

### 物理环境消融（图 3 g–i）
- `fig01_complete_trajectory_accuracy` → panel g（相对晴天配对变化棒棒糖图）
- `fig02_complete_trajectory_completeness` → panel h（MatchRate/Coverage 横向点图）
- `fig03_complete_trajectory_tail_error` → panel i（带 ±SD 阴影带的 P90/P95 折线图）

数据：`data/weather_physical_ablation_metrics.csv`（按轮整理值，含 3 轮）  
来源：天气结果 `coherent_baseline_pipeline/results/all_complete_weather/all_complete_per_round.csv`，晴天基线取 `all_complete_recollect/all_complete_per_round.csv` 的 round 0–2。  
口径：`category=all`、`zone=overall`；Town01 + HutbCarlaCity；Sunny/Rain/Fog/Night；3 轮。

## 运行

```bash
pip install -r requirements.txt
python3 plot_fig2_3_subfigures.py
```

输出到本目录下的 `figures/`，每张子图同时输出 PDF 和 300 dpi PNG。
