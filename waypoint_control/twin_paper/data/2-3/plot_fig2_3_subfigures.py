"""绘制 2.3 节三类消融的九张独立子图（不含总图 all.pdf 的排版代码）。

总图 all.pdf 由用户手工排版；本脚本只生成各独立子图，输出到 figures/：
  模块消融 a-c:
    fig01_module_trajectory_accuracy.pdf / .png
    fig02_module_trajectory_completeness.pdf / .png
    fig03_module_trajectory_tail_error.pdf / .png
  系统环境消融 d-f:
    fig01_system_trajectory_accuracy.pdf / .png
    fig02_system_trajectory_completeness.pdf / .png
    fig03_system_trajectory_tail_error.pdf / .png
  物理环境消融 g-i:
    fig01_complete_trajectory_accuracy.pdf / .png
    fig02_complete_trajectory_completeness.pdf / .png
    fig03_complete_trajectory_tail_error.pdf / .png

数据：
  data/module_ablation_metrics.csv
  data/system_environment_ablation_metrics.csv
  data/weather_physical_ablation_metrics.csv
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

SURFACE = "#ffffff"
INK = "#1a1a1a"
INK2 = "#4d4d4d"
GRID = "#ececec"
AXIS = "#555555"

# Reference-paper inspired Okabe-Ito palette
BLUE = "#0072B2"
SKY = "#56B4E9"
VERMILLION = "#D55E00"
LIGHT_VERMILLION = "#F2A47C"
OI_ORANGE = "#E69F00"
OI_GREEN = "#009E73"
OI_BLUE = BLUE
OI_VERMILLION = VERMILLION
OI_PURPLE = "#D56FA8"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 6.4,
    "axes.titlesize": 7.5,
    "axes.labelsize": 6.3,
    "xtick.labelsize": 5.5,
    "ytick.labelsize": 5.5,
    "legend.fontsize": 5.2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.62,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
MODULE_CSV = DATA_DIR / "module_ablation_metrics.csv"
SYSTEM_CSV = DATA_DIR / "system_environment_ablation_metrics.csv"
WEATHER_CSV = DATA_DIR / "weather_physical_ablation_metrics.csv"
OUT_DIR = HERE / "figures"

MODULE_VARIANTS = [
    ("full", "Full"),
    ("no_feature", "No feature"),
    ("shuffle", "Shuffle"),
    ("dim32", "Dim 32"),
    ("dim16", "Dim 16"),
    ("dim8", "Dim 8"),
]
SYSTEM_VARIANTS = [
    ("baseline", "Baseline"),
    ("camera_off_2", "Camera\noff 2"),
    ("camera_off_4", "Camera\noff 4"),
    ("camera_off_6", "Camera\noff 6"),
    ("lidar_drop_10", "LiDAR\ndrop 10%"),
    ("lidar_drop_20", "LiDAR\ndrop 20%"),
    ("lidar_drop_30", "LiDAR\ndrop 30%"),
    ("lidar_noise_01", "LiDAR\nnoise 0.1"),
    ("lidar_noise_02", "LiDAR\nnoise 0.2"),
    ("v2x_drop_10", "V2X\ndrop 10%"),
    ("v2x_drop_20", "V2X\ndrop 20%"),
    ("v2x_drop_30", "V2X\ndrop 30%"),
    ("clutter_10", "Clutter\n10"),
]
SYS_MAP_T = ("Town01", "Town01")
SYS_MAP_H = ("HutbCarlaCity", "Hutb")
WEATHER_SPECS = [
    ("sunny", "Sunny", OI_ORANGE, "o"),
    ("rain", "Rain", OI_BLUE, "s"),
    ("fog", "Fog", OI_GREEN, "^"),
    ("night", "Night", OI_PURPLE, "D"),
]



# ---------------------------------------------------------------------------
# 公共绘图工具
# ---------------------------------------------------------------------------

def style(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.55)
    ax.tick_params(colors=INK2, length=2.0, width=0.55, pad=1.5)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.45)
        ax.set_axisbelow(True)

def panel_title(ax, text, subtitle=None):
    ax.set_title(
        text, loc="left", color=INK, fontsize=7.5, fontweight="bold",
        pad=10 if subtitle else 3.5,
    )
    if subtitle:
        ax.text(
            0.0, 1.015, subtitle, transform=ax.transAxes, color=INK2,
            fontsize=5.1, va="bottom", ha="left",
        )

def save(fig, out_dir, stem):
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(out_dir / f"{stem}.{suffix}", dpi=300, facecolor=SURFACE)
    plt.close(fig)



# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------

def load_module_data():
    values = {}
    with MODULE_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["variant"], row["map"], row["metric"])
            values[key] = (float(row["mean"]), float(row["std"]))
    return values

def load_system_data():
    values = {}
    with SYSTEM_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["variant"], row["map"], row["metric"])
            values[key] = (float(row["mean"]), float(row["std"]))
    return values

def load_weather_data():
    values = {}
    with WEATHER_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["map"], row["weather"], row["metric"])
            values.setdefault(key, []).append(float(row["value"]))
    return values

def mean_std(values, map_key, weather, metric):
    arr = np.asarray(values[(map_key, weather, metric)], dtype=float)
    arr = arr[np.isfinite(arr)]
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return mean, std



# ---------------------------------------------------------------------------
# 模块消融（a-c）
# ---------------------------------------------------------------------------

def module_accuracy(ax, values):
    """2D scatter: Track-ADE vs Track-FDE (vivid blue/orange maps, variant markers)."""
    map_specs = [
        ("Town01", "Town01", BLUE),
        ("Town10HD_Opt", "Town10", VERMILLION),
    ]
    variant_markers = {
        "full": ("*", 8.2),
        "no_feature": ("s", 4.8),
        "shuffle": ("^", 5.0),
        "dim32": ("D", 4.8),
        "dim16": ("v", 5.0),
        "dim8": ("P", 5.2),
    }
    var_handles = []
    map_handles = []
    for variant, label in MODULE_VARIANTS:
        marker, _size = variant_markers[variant]
        var_handles.append(Line2D(
            [0], [0], marker=marker, linestyle="None", markersize=5.0,
            markerfacecolor="#666666", markeredgecolor="none",
            label=label,
        ))
    for map_key, map_label, color in map_specs:
        for variant, label in MODULE_VARIANTS:
            m_x, s_x = values[(variant, map_key, "Track-ADE")]
            m_y, s_y = values[(variant, map_key, "Track-FDE")]
            marker, size = variant_markers[variant]
            ax.plot(
                m_x, m_y, linestyle="none", marker=marker, markersize=size,
                markerfacecolor=color, markeredgecolor=SURFACE,
                markeredgewidth=0.55 if variant != "full" else 0.6,
                alpha=0.95, zorder=4,
            )
            # 只给 Full 基线点加简短文字，避免 12 个标签重叠
            if variant == "full":
                dx = 0.008 if map_label == "Town01" else -0.008
                dy = 0.04 if map_label == "Town01" else -0.09
                ax.text(
                    m_x + dx, m_y + dy, f"{map_label} Full",
                    color=color, fontsize=5.1, fontweight="bold",
                    ha="left" if dx > 0 else "right", va="bottom" if dy > 0 else "top",
                )
        map_handles.append(Line2D(
            [0], [0], marker="o", linestyle="None", markersize=4.6,
            markerfacecolor=color, markeredgecolor="none", label=map_label,
        ))

    ax.set_xlim(0.48, 0.725)
    ax.set_xticks([0.50, 0.55, 0.60, 0.65, 0.70])
    ax.set_ylim(0.90, 2.02)
    ax.set_yticks([1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
    ax.set_xlabel("Track-ADE (m)")
    ax.set_ylabel("Track-FDE (m)")
    handles = map_handles + var_handles
    ax.legend(
        handles=handles, loc="upper center", ncol=4, frameon=False,
        handlelength=1.0, handletextpad=0.35, columnspacing=0.8,
        borderaxespad=0.12,
    )
    panel_title(
        ax, "Module ablation: trajectory accuracy",
        "Track-ADE vs Track-FDE, cross-junction matched trajectories; mean over 3 rounds",
    )
    style(ax, grid_axis="both")

def module_completeness(ax, values):
    y = np.arange(len(MODULE_VARIANTS), dtype=float)
    series = [
        ("Town01 MatchRate", "Town01", "Track-MatchRate", BLUE, "o", False),
        ("Town01 Coverage", "Town01", "Track-Coverage", BLUE, "s", True),
        ("Town10 MatchRate", "Town10HD_Opt", "Track-MatchRate", VERMILLION, "o", False),
        ("Town10 Coverage", "Town10HD_Opt", "Track-Coverage", VERMILLION, "s", True),
    ]
    n = len(series)
    lane = 0.18
    handles = []
    for i, (label, map_key, metric, color, marker, is_open) in enumerate(series):
        means, stds = [], []
        for variant, _ in MODULE_VARIANTS:
            m, s = values[(variant, map_key, metric)]
            means.append(m * 100.0)
            stds.append(s * 100.0)
        yy = y + (i - (n - 1) / 2.0) * lane
        ax.errorbar(
            means, yy, xerr=stds, fmt="none", ecolor=color,
            elinewidth=0.6, capsize=1.25, capthick=0.55, zorder=3,
            alpha=0.95,
        )
        face = SURFACE if is_open else color
        edge = color if is_open else SURFACE
        ax.plot(
            means, yy, linestyle="none", marker=marker, markersize=4.0,
            markerfacecolor=face, markeredgecolor=edge,
            markeredgewidth=0.8 if is_open else 0.5, zorder=4,
        )
        handles.append(Line2D(
            [0], [0], marker=marker, linestyle="None", markersize=4.0,
            markerfacecolor=face, markeredgecolor=edge if is_open else "none",
            markeredgewidth=0.8 if is_open else 0.5, label=label,
        ))

    ax.set_yticks(y, [label for _, label in MODULE_VARIANTS])
    ax.set_ylim(len(MODULE_VARIANTS) - 0.45, -1.0)
    ax.set_xlim(-2, 62)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax.set_xlabel("Percent (%)")
    ax.legend(
        handles=handles, loc="upper center", ncol=n, frameon=False,
        handlelength=1.0, handletextpad=0.3, columnspacing=0.65,
        borderaxespad=0.08,
    )
    panel_title(
        ax, "Module ablation: trajectory completeness",
        "ReID variants, cross-junction matched trajectories, all targets; mean ± SD",
    )
    style(ax, grid_axis="x")

def module_tail(ax, values):
    """Paired range plot: P90 to P95 for each ReID variant and map."""
    y = np.arange(len(MODULE_VARIANTS), dtype=float)
    map_specs = [
        ("Town01", "Town01", BLUE, -0.16),
        ("Town10HD_Opt", "Town10", VERMILLION, 0.16),
    ]
    handles = []
    for map_key, map_label, color, offset in map_specs:
        for i, (variant, _label) in enumerate(MODULE_VARIANTS):
            m90, s90 = values[(variant, map_key, "P90")]
            m95, s95 = values[(variant, map_key, "P95")]
            yy = i + offset
            ax.plot(
                [m90, m95], [yy, yy], color=color, linewidth=1.25,
                alpha=0.55, zorder=2,
            )
            ax.errorbar(
                [m90, m95], [yy, yy], xerr=[s90, s95], fmt="none",
                ecolor=color, elinewidth=0.55, capsize=1.0, capthick=0.55,
                alpha=0.75, zorder=3,
            )
            ax.plot(
                m90, yy, marker="o", markersize=3.8, markerfacecolor=color,
                markeredgecolor=SURFACE, markeredgewidth=0.45, zorder=4,
            )
            ax.plot(
                m95, yy, marker="D", markersize=3.9, markerfacecolor=SURFACE,
                markeredgecolor=color, markeredgewidth=0.85, zorder=4,
            )
        handles.append(Line2D(
            [0], [0], color=color, linewidth=1.25, marker="o",
            markersize=3.8, markerfacecolor=color, markeredgecolor="none",
            label=f"{map_label} P90",
        ))
        handles.append(Line2D(
            [0], [0], color=color, linewidth=1.25, marker="D",
            markersize=3.9, markerfacecolor=SURFACE, markeredgecolor=color,
            markeredgewidth=0.85, label=f"{map_label} P95",
        ))
    ax.set_yticks(y, [label for _, label in MODULE_VARIANTS])
    ax.set_ylim(len(MODULE_VARIANTS) - 0.5, -0.85)
    ax.set_xlim(1.1, 2.85)
    ax.set_xticks([1.2, 1.5, 1.8, 2.1, 2.4, 2.7])
    ax.set_xlabel("Error (m)")
    ax.legend(
        handles=handles, loc="upper center", ncol=4, frameon=False,
        handlelength=1.5, handletextpad=0.35, columnspacing=0.8,
        borderaxespad=0.12,
    )
    panel_title(
        ax, "Module ablation: trajectory tail error",
        "P90 → P95 range, cross-junction matched trajectories; mean ± SD",
    )
    style(ax, grid_axis="x")



# ---------------------------------------------------------------------------
# 系统环境消融（d-f）
# ---------------------------------------------------------------------------

def system_accuracy(ax, values):
    """Diverging lollipop: accuracy change relative to baseline."""
    base_variant = "baseline"
    base_vals = {}
    for map_key in (SYS_MAP_T[0], SYS_MAP_H[0]):
        for metric in ("Track-ADE", "Track-FDE"):
            base_vals[(map_key, metric)] = values[(base_variant, map_key, metric)][0]

    variants = [(v, lab) for v, lab in SYSTEM_VARIANTS if v != base_variant]
    y = np.arange(len(variants), dtype=float)
    series = [
        ("Town01 Track-ADE", SYS_MAP_T[0], "Track-ADE", BLUE, "o", False),
        ("Town01 Track-FDE", SYS_MAP_T[0], "Track-FDE", BLUE, "s", True),
        ("Hutb Track-ADE", SYS_MAP_H[0], "Track-ADE", VERMILLION, "o", False),
        ("Hutb Track-FDE", SYS_MAP_H[0], "Track-FDE", VERMILLION, "s", True),
    ]
    n = len(series)
    lane = 0.17
    handles = []
    ax.axvline(0.0, color=INK2, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
    for i, (label, map_key, metric, color, marker, is_open) in enumerate(series):
        deltas = []
        for variant, _lab in variants:
            val = values[(variant, map_key, metric)][0]
            base = base_vals[(map_key, metric)]
            deltas.append((val - base) / base * 100.0)
        yy = y + (i - (n - 1) / 2.0) * lane
        for yi, d in zip(yy, deltas):
            ax.plot([0.0, d], [yi, yi], color=color, linewidth=1.1, alpha=0.45, zorder=2)
        face = SURFACE if is_open else color
        ax.plot(
            deltas, yy, linestyle="none", marker=marker, markersize=3.4,
            markerfacecolor=face, markeredgecolor=color,
            markeredgewidth=0.85 if is_open else 0.45, zorder=4,
        )
        handles.append(Line2D(
            [0], [0], color=color, linestyle="None", marker=marker,
            markersize=3.4, markerfacecolor=face, markeredgecolor=color,
            markeredgewidth=0.85 if is_open else 0.45, label=label,
        ))

    ax.set_yticks(y, [lab for _v, lab in variants])
    ax.set_ylim(len(variants) - 0.45, -1.0)
    ax.set_xlim(-25, 65)
    ax.set_xticks([-20, -10, 0, 10, 20, 30, 40, 50, 60])
    ax.set_xlabel("Change vs baseline (%)")
    ax.legend(
        handles=handles, loc="upper center", ncol=n, frameon=False,
        handlelength=1.0, handletextpad=0.3, columnspacing=0.85,
        borderaxespad=0.1,
    )
    panel_title(
        ax, "System environment ablation: trajectory accuracy",
        "Relative change vs baseline, all-complete trajectories; mean over 3 rounds",
    )
    style(ax, grid_axis="x")

def system_completeness(ax, values):
    y = np.arange(len(SYSTEM_VARIANTS), dtype=float)
    series = [
        ("Town01 MatchRate", SYS_MAP_T[0], "Track-MatchRate", BLUE, "o", False),
        ("Town01 Coverage", SYS_MAP_T[0], "Track-Coverage", BLUE, "s", True),
        ("Hutb MatchRate", SYS_MAP_H[0], "Track-MatchRate", VERMILLION, "o", False),
        ("Hutb Coverage", SYS_MAP_H[0], "Track-Coverage", VERMILLION, "s", True),
    ]
    n = len(series)
    lane = 0.18
    handles = []
    for i, (label, map_key, metric, color, marker, is_open) in enumerate(series):
        means, stds = [], []
        for variant, _ in SYSTEM_VARIANTS:
            m, s = values[(variant, map_key, metric)]
            means.append(m * 100.0)
            stds.append(s * 100.0)
        yy = y + (i - (n - 1) / 2.0) * lane
        ax.errorbar(
            means, yy, xerr=stds, fmt="none", ecolor=color,
            elinewidth=0.55, capsize=1.1, capthick=0.5, zorder=3,
            alpha=0.95,
        )
        face = SURFACE if is_open else color
        edge = color if is_open else SURFACE
        ax.plot(
            means, yy, linestyle="none", marker=marker, markersize=3.8,
            markerfacecolor=face, markeredgecolor=edge,
            markeredgewidth=0.8 if is_open else 0.5, zorder=4,
        )
        handles.append(Line2D(
            [0], [0], marker=marker, linestyle="None", markersize=3.8,
            markerfacecolor=face, markeredgecolor=edge if is_open else "none",
            markeredgewidth=0.8 if is_open else 0.5, label=label,
        ))

    ax.set_yticks(y, [label for _, label in SYSTEM_VARIANTS])
    ax.set_ylim(len(SYSTEM_VARIANTS) - 0.45, -1.0)
    ax.set_xlim(88.5, 100.5)
    ax.set_xticks([90, 92, 94, 96, 98, 100])
    ax.set_xlabel("Percent (%)")
    ax.legend(
        handles=handles, loc="upper center", ncol=n, frameon=False,
        handlelength=1.0, handletextpad=0.3, columnspacing=0.9,
        borderaxespad=0.1,
    )
    panel_title(
        ax, "System environment ablation: trajectory completeness",
        "All-complete trajectories, all targets; mean ± SD over 3 rounds",
    )
    style(ax, grid_axis="x")

def system_tail(ax, values):
    """Scatter P90 vs P95: maps colored blue/orange, perturbation family by marker."""
    def family_spec(variant):
        if variant == "baseline":
            return "Baseline", "*", 8.0
        if variant.startswith("camera_off"):
            return "Camera off", "o", 4.3
        if variant.startswith("lidar_drop"):
            return "LiDAR drop", "s", 4.2
        if variant.startswith("lidar_noise"):
            return "LiDAR noise", "^", 4.6
        if variant.startswith("v2x_drop"):
            return "V2X drop", "D", 4.2
        return "Clutter", "v", 4.8

    family_handles = {}
    map_handles = []
    map_specs = [(SYS_MAP_T[0], "Town01", BLUE), (SYS_MAP_H[0], "Hutb", VERMILLION)]
    for map_key, map_label, color in map_specs:
        for variant, _lab in SYSTEM_VARIANTS:
            fam, marker, size = family_spec(variant)
            p90, s90 = values[(variant, map_key, "P90")]
            p95, s95 = values[(variant, map_key, "P95")]
            ax.plot(
                p90, p95, linestyle="none", marker=marker, markersize=size,
                markerfacecolor=color, markeredgecolor=SURFACE,
                markeredgewidth=0.55 if variant != "baseline" else 0.65,
                alpha=0.95, zorder=4,
            )
            if fam not in family_handles:
                family_handles[fam] = Line2D(
                    [0], [0], marker=marker, linestyle="None", markersize=4.4,
                    markerfacecolor="#555555", markeredgecolor="none", label=fam,
                )
        map_handles.append(Line2D(
            [0], [0], marker="o", linestyle="None", markersize=4.4,
            markerfacecolor=color, markeredgecolor="none", label=map_label,
        ))

    # 只标注几个关键点，避免 26 个标签重叠
    key_labels = {
        ("lidar_noise_02", SYS_MAP_T[0]): ("Noise 0.2", 0.006, 0.008),
        ("clutter_10", SYS_MAP_H[0]): ("Clutter", 0.006, 0.008),
        ("baseline", SYS_MAP_T[0]): ("Town01 Base", 0.004, -0.012),
        ("baseline", SYS_MAP_H[0]): ("Hutb Base", 0.004, -0.012),
    }
    for (variant, map_key), (text, dx, dy) in key_labels.items():
        color = BLUE if map_key == SYS_MAP_T[0] else VERMILLION
        p90 = values[(variant, map_key, "P90")][0]
        p95 = values[(variant, map_key, "P95")][0]
        ax.text(p90 + dx, p95 + dy, text, color=color, fontsize=4.9, va="center")

    ax.set_xlim(0.245, 0.375)
    ax.set_xticks([0.25, 0.30, 0.35])
    ax.set_ylim(0.42, 0.73)
    ax.set_yticks([0.45, 0.50, 0.55, 0.60, 0.65, 0.70])
    ax.set_xlabel("P90 error (m)")
    ax.set_ylabel("P95 error (m)")
    handles = map_handles + list(family_handles.values())
    ax.legend(
        handles=handles, loc="upper center", ncol=4, frameon=False,
        handlelength=1.0, handletextpad=0.3, columnspacing=0.7,
        borderaxespad=0.1,
    )
    panel_title(
        ax, "System environment ablation: trajectory tail error",
        "P90 vs P95 of all-complete trajectories, all targets; mean over 3 rounds",
    )
    style(ax, grid_axis="both")



# ---------------------------------------------------------------------------
# 物理环境消融（g-i）
# ---------------------------------------------------------------------------

def physical_accuracy(ax, values):
    """Paired change from sunny baseline (per-round paired differences)."""
    rows = [
        ("Town01", "Track-ADE", "Town01\nTrack-ADE"),
        ("Town01", "Track-FDE", "Town01\nTrack-FDE"),
        ("HutbCarlaCity", "Track-ADE", "Hutb\nTrack-ADE"),
        ("HutbCarlaCity", "Track-FDE", "Hutb\nTrack-FDE"),
    ]
    y = np.arange(len(rows), dtype=float)
    weathers = WEATHER_SPECS[1:]  # rain, fog, night vs sunny
    lane = 0.20
    handles = []
    # zero reference
    ax.axvline(0.0, color=INK2, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
    for i, (weather, label, color, marker) in enumerate(weathers):
        means, stds = [], []
        for map_key, metric, _ in rows:
            base = np.asarray(values[(map_key, "sunny", metric)], dtype=float)
            cur = np.asarray(values[(map_key, weather, metric)], dtype=float)
            diff = cur - base
            means.append(float(np.mean(diff)))
            stds.append(float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0)
        yy = y + (i - (len(weathers) - 1) / 2.0) * lane
        # lollipop stem from zero
        for yi, m in zip(yy, means):
            ax.plot([0.0, m], [yi, yi], color=color, linewidth=1.4, alpha=0.55, zorder=2)
        ax.errorbar(
            means, yy, xerr=stds, fmt="none", ecolor=color,
            elinewidth=0.65, capsize=1.3, capthick=0.65, zorder=3,
        )
        ax.plot(
            means, yy, linestyle="none", marker=marker, markersize=4.1,
            markerfacecolor=color, markeredgecolor=SURFACE,
            markeredgewidth=0.6, zorder=4,
        )
        handles.append(Line2D(
            [0], [0], marker=marker, linestyle="None", markersize=4.1,
            markerfacecolor=color, markeredgecolor="none", label=label,
        ))
    ax.set_yticks(y, [lab for _, _, lab in rows])
    ax.set_ylim(len(rows) - 0.45, -0.95)
    ax.set_xlim(-0.045, 0.065)
    ax.set_xticks([-0.04, -0.02, 0.0, 0.02, 0.04, 0.06])
    ax.set_xlabel("Error change vs sunny (m)")
    ax.legend(
        handles=handles, loc="upper center", ncol=3, frameon=False,
        handlelength=1.0, handletextpad=0.3, columnspacing=0.9,
        borderaxespad=0.1,
    )
    panel_title(
        ax, "Complete-trajectory accuracy",
        "Paired change from sunny baseline; mean ± SD over 3 rounds",
    )
    style(ax, grid_axis="x")

def physical_completeness(ax, values):
    rows = [
        ("Town01", "Town01\nMatchRate", "Track-MatchRate"),
        ("Town01", "Town01\nCoverage", "Track-Coverage"),
        ("HutbCarlaCity", "Hutb\nMatchRate", "Track-MatchRate"),
        ("HutbCarlaCity", "Hutb\nCoverage", "Track-Coverage"),
    ]
    y = np.arange(len(rows), dtype=float)
    n = len(WEATHER_SPECS)
    lane = 0.18
    handles = []
    for i, (weather, label, color, marker) in enumerate(WEATHER_SPECS):
        means, stds = [], []
        for map_key, _short, metric in rows:
            m, s = mean_std(values, map_key, weather, metric)
            means.append(m * 100.0)
            stds.append(s * 100.0)
        yy = y + (i - (n - 1) / 2.0) * lane
        ax.errorbar(
            means, yy, xerr=stds, fmt="none", ecolor=color,
            elinewidth=0.6, capsize=1.25, capthick=0.55, zorder=3,
            alpha=0.95,
        )
        ax.plot(
            means, yy, linestyle="none", marker=marker, markersize=4.0,
            markerfacecolor=color, markeredgecolor=SURFACE,
            markeredgewidth=0.55, zorder=4,
        )
        handles.append(Line2D(
            [0], [0], marker=marker, linestyle="None", markersize=4.0,
            markerfacecolor=color, markeredgecolor="none", label=label,
        ))

    ax.set_yticks(y, [label for _map, label, _metric in rows])
    ax.set_ylim(len(rows) - 0.45, -0.95)
    ax.set_xlim(89.8, 97.8)
    ax.set_xticks([90, 92, 94, 96])
    ax.set_xlabel("Percent (%)")
    ax.legend(
        handles=handles, loc="upper center", ncol=n, frameon=False,
        handlelength=1.0, handletextpad=0.3, columnspacing=0.85,
        borderaxespad=0.1,
    )
    panel_title(
        ax, "Complete-trajectory completeness",
        "Track-MatchRate / Track-Coverage, all targets; mean ± SD over 3 rounds",
    )
    style(ax, grid_axis="x")

def physical_tail(ax, values):
    """Tail error as mean lines with ±SD bands."""
    x = np.arange(len(WEATHER_SPECS), dtype=float)
    # Map colors use the reference's primary blue/orange contrast pair.
    series = [
        ("Town01 P90", "Town01", "P90", OI_BLUE, "o", "-"),
        ("Town01 P95", "Town01", "P95", OI_BLUE, "^", "--"),
        ("Hutb P90", "HutbCarlaCity", "P90", OI_VERMILLION, "s", "-"),
        ("Hutb P95", "HutbCarlaCity", "P95", OI_VERMILLION, "D", "--"),
    ]
    handles = []
    for label, map_key, metric, color, marker, linestyle in series:
        means, stds = [], []
        for weather, _wlabel, _wc, _wm in WEATHER_SPECS:
            m, sd = mean_std(values, map_key, weather, metric)
            means.append(m)
            stds.append(sd)
        means = np.asarray(means)
        stds = np.asarray(stds)
        ax.fill_between(
            x, means - stds, means + stds, color=color, alpha=0.14,
            linewidth=0, zorder=2,
        )
        ax.plot(
            x, means, color=color, linewidth=1.3, linestyle=linestyle,
            marker=marker, markersize=4.1, markerfacecolor=SURFACE if linestyle == "--" else color,
            markeredgecolor=color, markeredgewidth=0.8 if linestyle == "--" else 0.5,
            zorder=3, label=label,
        )
        handles.append(Line2D(
            [0], [0], color=color, linewidth=1.3, linestyle=linestyle,
            marker=marker, markersize=4.1,
            markerfacecolor=SURFACE if linestyle == "--" else color,
            markeredgecolor=color, markeredgewidth=0.8 if linestyle == "--" else 0.5,
            label=label,
        ))

    ax.set_xticks(x, [label for _weather, label, _color, _marker in WEATHER_SPECS])
    ax.set_xlim(-0.25, len(WEATHER_SPECS) - 0.75)
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
    ax.set_ylabel("Error (m)")
    ax.legend(
        handles=handles, loc="upper center", ncol=4, frameon=False,
        handlelength=1.5, handletextpad=0.35, columnspacing=0.85,
        borderaxespad=0.12,
    )
    panel_title(
        ax, "Complete-trajectory tail error",
        "P90 / P95; mean with ± SD band over 3 rounds",
    )
    style(ax, grid_axis="y")


def _draw_panel(values, fn, size, margins, stem):
    fig, ax = plt.subplots(figsize=size)
    left, right, bottom, top = margins
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
    fn(ax, values)
    save(fig, OUT_DIR, stem)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 模块消融 a--c
    module_values = load_module_data()
    for stem, fn, size in [
        ("fig01_module_trajectory_accuracy", module_accuracy, (4.9, 4.15)),
        ("fig02_module_trajectory_completeness", module_completeness, (5.2, 3.45)),
        ("fig03_module_trajectory_tail_error", module_tail, (5.2, 3.8)),
    ]:
        _draw_panel(module_values, fn, size, (0.12, 0.985, 0.13, 0.86), stem)

    # 系统环境消融 d--f
    system_values = load_system_data()
    for stem, fn, size, margins in [
        ("fig01_system_trajectory_accuracy", system_accuracy, (5.8, 4.85),
         (0.15, 0.985, 0.13, 0.865)),
        ("fig02_system_trajectory_completeness", system_completeness, (6.6, 5.25),
         (0.115, 0.985, 0.13, 0.875)),
        ("fig03_system_trajectory_tail_error", system_tail, (5.5, 4.35),
         (0.12, 0.985, 0.135, 0.865)),
    ]:
        _draw_panel(system_values, fn, size, margins, stem)

    # 物理环境消融 g--i
    weather_values = load_weather_data()
    for stem, fn, size, margins in [
        ("fig01_complete_trajectory_accuracy", physical_accuracy, (5.0, 3.05),
         (0.145, 0.985, 0.17, 0.865)),
        ("fig02_complete_trajectory_completeness", physical_completeness, (4.3, 3.15),
         (0.175, 0.985, 0.155, 0.865)),
        ("fig03_complete_trajectory_tail_error", physical_tail, (4.6, 3.25),
         (0.11, 0.985, 0.15, 0.86)),
    ]:
        _draw_panel(weather_values, fn, size, margins, stem)

    print(f"[fig2-3 subfigures] saved 9 independent panels to {OUT_DIR}")


if __name__ == "__main__":
    main()
