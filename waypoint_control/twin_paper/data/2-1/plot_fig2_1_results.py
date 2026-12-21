"""绘制论文 2.1 节四图回收基线实验的轨迹级指标图与各子图。

读取：
  data/recollect_metrics_summary.csv  (4 图 × 10 轮的轨迹级汇总指标)
输出：
  figures/fig_all_trajectory.pdf / .png               (6 面板总组图)
  figures/fig01_overall_error.pdf / .png              ~
  figures/fig06_error_percentiles.pdf / .png          (独立子图)

配色、字体与论文图 2-4 / 2-5 保持一致（蓝色系）。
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
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BLUE = "#257de0"
BLUE_MID = "#84b9f3"
BLUE_LIGHT = "#cce3fd"
BLUE_DARK = "#1757ac"
GRAY = "#b8b8b8"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 6.5,
    "axes.titlesize": 7.4,
    "axes.labelsize": 6.4,
    "xtick.labelsize": 5.7,
    "ytick.labelsize": 5.7,
    "legend.fontsize": 5.3,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.55,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

HERE = Path(__file__).resolve().parent
DATA_CSV = HERE / "data" / "recollect_metrics_summary.csv"
OUT_DIR = HERE / "figures"

MAP_ORDER = [
    ("Town01", "Town01"),
    ("Town10HD_Opt", "Town10"),
    ("HutbCarlaCity", "Hutb"),
    ("baidutest2test", "Zhongdian"),
]
MAP_LABELS = [label for _, label in MAP_ORDER]
MAP_KEYS = [key for key, _ in MAP_ORDER]


# ---------------------------------------------------------------------------
# 数据加载与统计
# ---------------------------------------------------------------------------
def load_data():
    rows = {}
    rounds = set()
    with DATA_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            r = int(row["round"])
            rounds.add(r)
            rows[(row["map"], r)] = row
    rounds = sorted(rounds)

    def series(map_key, column):
        return np.asarray(
            [float(rows[(map_key, r)][column]) for r in rounds], dtype=float
        )

    return series, rounds


def mean_std(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    return mean, std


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
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)


def panel_title(ax, letter, text, subtitle=None):
    ax.set_title(
        f"({letter})  {text}",
        loc="left", color=INK, fontsize=7.4, fontweight="semibold",
        pad=10 if subtitle else 3.5,
    )
    if subtitle:
        ax.text(
            0.0, 1.015, subtitle, transform=ax.transAxes, color=INK2,
            fontsize=5.1, va="bottom", ha="left",
        )


def grouped_bars(
    ax, groups, series, ylabel, letter, title,
    subtitle=None, ylim=None, yticks=None,
):
    x = np.arange(len(groups), dtype=float)
    n = len(series)
    bar_width = 0.26
    handles = []
    for i, (label, means, stds, color) in enumerate(series):
        offset = (i - (n - 1) / 2.0) * bar_width * 1.06
        ax.bar(
            x + offset, means, width=bar_width * 0.92, color=color,
            edgecolor="none", zorder=3, label=label,
        )
        ax.errorbar(
            x + offset, means, yerr=stds, fmt="none", ecolor=INK2,
            elinewidth=0.55, capsize=1.35, capthick=0.55, zorder=4,
        )
        handles.append(Patch(facecolor=color, edgecolor="none", label=label))
    ax.set_xticks(x, groups)
    ax.set_xlim(-0.55, len(groups) - 0.45)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if yticks is not None:
        ax.set_yticks(yticks)
    ax.set_ylabel(ylabel)
    ax.legend(
        handles=handles, loc="upper center", ncol=n, frameon=False,
        handlelength=0.9, handletextpad=0.3, columnspacing=0.85,
        borderaxespad=0.15,
    )
    panel_title(ax, letter, title, subtitle)
    style(ax, grid_axis="y")


def horizontal_dot_plot(
    ax, groups, series, xlabel, letter, title,
    subtitle=None, xlim=None, xticks=None,
):
    y = np.arange(len(groups), dtype=float)
    n = len(series)
    lane = 0.21
    handles = []
    for i, (label, means, stds, color, marker) in enumerate(series):
        yy = y + (i - (n - 1) / 2.0) * lane
        ax.errorbar(
            means, yy, xerr=stds, fmt="none", ecolor=color,
            elinewidth=0.55, capsize=1.35, capthick=0.55, zorder=3,
            alpha=0.95,
        )
        ax.plot(
            means, yy, linestyle="none", marker=marker, markersize=3.7,
            markerfacecolor=color, markeredgecolor=SURFACE,
            markeredgewidth=0.5, zorder=4,
        )
        handles.append(Line2D(
            [0], [0], marker=marker, linestyle="None", markersize=3.8,
            markerfacecolor=color, markeredgecolor="none", label=label,
        ))
    ax.set_yticks(y, groups)
    ax.set_ylim(len(groups) - 0.45, -0.95)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if xticks is not None:
        ax.set_xticks(xticks)
    ax.set_xlabel(xlabel)
    ax.legend(
        handles=handles, loc="upper center", ncol=n, frameon=False,
        handlelength=1.0, handletextpad=0.3, columnspacing=0.85,
        borderaxespad=0.1,
    )
    panel_title(ax, letter, title, subtitle)
    style(ax, grid_axis="x")


def line_with_errors(
    ax, groups, series, ylabel, letter, title,
    subtitle=None, ylim=None, yticks=None,
):
    x = np.arange(len(groups), dtype=float)
    handles = []
    for label, means, stds, color, marker in series:
        ax.errorbar(
            x, means, yerr=stds, color=color, ecolor=color,
            elinewidth=0.55, capsize=1.35, capthick=0.55,
            marker=marker, markersize=3.8, markerfacecolor=color,
            markeredgecolor=SURFACE, markeredgewidth=0.5,
            linewidth=1.05, zorder=3, label=label,
        )
        handles.append(Line2D(
            [0], [0], color=color, linewidth=1.05, marker=marker,
            markersize=3.8, markerfacecolor=color, markeredgecolor=SURFACE,
            markeredgewidth=0.5, label=label,
        ))
    ax.set_xticks(x, groups)
    ax.set_xlim(-0.45, len(groups) - 0.55)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if yticks is not None:
        ax.set_yticks(yticks)
    ax.set_ylabel(ylabel)
    ax.legend(
        handles=handles, loc="upper center", ncol=len(series), frameon=False,
        handlelength=1.2, handletextpad=0.3, columnspacing=0.85,
        borderaxespad=0.1,
    )
    panel_title(ax, letter, title, subtitle)
    style(ax, grid_axis="y")


# ---------------------------------------------------------------------------
# 2.1 六个子图
# ---------------------------------------------------------------------------
def p_overall_error(ax, series):
    ade_m, ade_s = [], []
    fde_m, fde_s = [], []
    for key in MAP_KEYS:
        m, s = mean_std(series(key, "all_ADE_m"))
        ade_m.append(m); ade_s.append(s)
        m, s = mean_std(series(key, "all_FDE_m"))
        fde_m.append(m); fde_s.append(s)
    grouped_bars(
        ax, MAP_LABELS,
        [
            ("ADE", np.asarray(ade_m), np.asarray(ade_s), BLUE_MID),
            ("FDE", np.asarray(fde_m), np.asarray(fde_s), BLUE_DARK),
        ],
        ylabel="Error (m)", letter="a", title="Overall trajectory error",
        subtitle="mean ± SD over 10 rounds",
        ylim=(0, 0.35), yticks=[0, 0.1, 0.2, 0.3],
    )


def p_completeness(ax, series):
    specs = [
        ("MatchRate", "all_MatchRate_pct", BLUE, "o"),
        ("Coverage", "all_Coverage_pct", BLUE_MID, "s"),
        ("TMR", "all_TrackMatchRate_pct", BLUE_DARK, "^"),
    ]
    plotted = []
    for label, column, color, marker in specs:
        means, stds = [], []
        for key in MAP_KEYS:
            m, s = mean_std(series(key, column))
            means.append(m); stds.append(s)
        plotted.append(
            (label, np.asarray(means), np.asarray(stds), color, marker)
        )
    horizontal_dot_plot(
        ax, MAP_LABELS, plotted,
        xlabel="Percent (%)", letter="b", title="Trajectory completeness",
        subtitle="mean ± SD over 10 rounds",
        xlim=(50, 102), xticks=[50, 60, 70, 80, 90, 100],
    )


def p_category_ade(ax, series):
    plotted = []
    for label, column, color, marker in (
        ("Vehicle", "vehicle_TrackADE_m", BLUE_DARK, "o"),
        ("Person", "person_TrackADE_m", BLUE_MID, "s"),
    ):
        means, stds = [], []
        for key in MAP_KEYS:
            m, s = mean_std(series(key, column))
            means.append(m); stds.append(s)
        plotted.append(
            (label, np.asarray(means), np.asarray(stds), color, marker)
        )
    line_with_errors(
        ax, MAP_LABELS, plotted,
        ylabel="Track-ADE (m)", letter="c",
        title="Track-ADE by category",
        subtitle="vehicle vs person; mean ± SD",
        ylim=(0, 0.56), yticks=[0, 0.1, 0.2, 0.3, 0.4, 0.5],
    )


def p_category_matchrate(ax, series):
    """Vehicle 与 Person 的 MatchRate 成对点图（每个地图内两点连线）。"""
    veh_m, veh_s, per_m, per_s = [], [], [], []
    for key in MAP_KEYS:
        m, s = mean_std(series(key, "vehicle_MatchRate_pct"))
        veh_m.append(m); veh_s.append(s)
        m, s = mean_std(series(key, "person_MatchRate_pct"))
        per_m.append(m); per_s.append(s)
    veh_m, veh_s = np.asarray(veh_m), np.asarray(veh_s)
    per_m, per_s = np.asarray(per_m), np.asarray(per_s)
    y = np.arange(len(MAP_LABELS), dtype=float)
    for yi in range(len(MAP_LABELS)):
        ax.plot(
            [veh_m[yi], per_m[yi]], [yi, yi], color=GRAY,
            linewidth=0.85, zorder=2,
        )
    handles = []
    for label, means, stds, color, marker in (
        ("Vehicle", veh_m, veh_s, BLUE_DARK, "o"),
        ("Person", per_m, per_s, BLUE_MID, "s"),
    ):
        ax.errorbar(
            means, y, xerr=stds, fmt="none", ecolor=color,
            elinewidth=0.55, capsize=1.35, capthick=0.55, zorder=3,
            alpha=0.95,
        )
        ax.plot(
            means, y, linestyle="none", marker=marker, markersize=4.0,
            markerfacecolor=color, markeredgecolor=SURFACE,
            markeredgewidth=0.5, zorder=4,
        )
        handles.append(Line2D(
            [0], [0], marker=marker, linestyle="None", markersize=4.0,
            markerfacecolor=color, markeredgecolor="none", label=label,
        ))
    ax.set_yticks(y, MAP_LABELS)
    ax.set_ylim(len(MAP_LABELS) - 0.45, -0.95)
    ax.set_xlim(40, 102)
    ax.set_xticks([40, 50, 60, 70, 80, 90, 100])
    ax.set_xlabel("MatchRate (%)")
    ax.legend(
        handles=handles, loc="upper center", ncol=2, frameon=False,
        handlelength=1.0, handletextpad=0.3, columnspacing=0.85,
        borderaxespad=0.1,
    )
    panel_title(
        ax, "d", "MatchRate by category",
        "vehicle vs person; mean ± SD",
    )
    style(ax, grid_axis="x")


def p_round_scatter(ax, series):
    """每轮 Track-ADE vs MatchRate 散点图（四图各 10 轮，大标记为均值）。"""
    specs = [
        ("Town01", "Town01", BLUE_DARK, "o"),
        ("Town10HD_Opt", "Town10", BLUE, "s"),
        ("HutbCarlaCity", "Hutb", BLUE_MID, "^"),
        ("baidutest2test", "Zhongdian", BLUE_LIGHT, "D"),
    ]
    handles = []
    for key, label, color, marker in specs:
        x = series(key, "all_TrackADE_m")
        y = series(key, "all_MatchRate_pct")
        edge = BLUE if color == BLUE_LIGHT else SURFACE
        ax.scatter(
            x, y, s=15, marker=marker, facecolor=color, edgecolor=edge,
            linewidth=0.45, alpha=0.80, zorder=3,
        )
        mx = float(np.mean(x))
        my = float(np.mean(y))
        ax.scatter(
            [mx], [my], s=48, marker=marker, facecolor=color,
            edgecolor=INK, linewidth=0.65, zorder=5,
        )
        handles.append(Line2D(
            [0], [0], marker=marker, linestyle="None", markersize=4.0,
            markerfacecolor=color,
            markeredgecolor=edge if color == BLUE_LIGHT else "none",
            markeredgewidth=0.45, label=label,
        ))
    ax.set_xlim(0.10, 0.26)
    ax.set_xticks([0.10, 0.14, 0.18, 0.22, 0.26])
    ax.set_ylim(50, 117)
    ax.set_yticks([50, 60, 70, 80, 90, 100])
    ax.set_xlabel("Track-ADE (m)")
    ax.set_ylabel("MatchRate (%)")
    ax.legend(
        handles=handles, loc="upper center", ncol=4, frameon=False,
        handlelength=0.9, handletextpad=0.25, columnspacing=0.55,
        borderaxespad=0.1,
    )
    panel_title(
        ax, "e", "Per-round Error vs MatchRate",
        "10 rounds per map; large marker = mean",
    )
    style(ax, grid_axis="both")


def p_error_percentiles(ax, series):
    """四图匹配点误差分位数 P50/P90/P95（overall 完整轨迹集合）。"""
    specs = [
        ("P50", "all_P50_m", BLUE_MID, "o"),
        ("P90", "all_P90_m", BLUE, "s"),
        ("P95", "all_P95_m", BLUE_DARK, "^"),
    ]
    y = np.arange(len(MAP_LABELS), dtype=float)
    means_by_metric = {}
    stds_by_metric = {}
    for label, column, color, marker in specs:
        means, stds = [], []
        for key in MAP_KEYS:
            m, s = mean_std(series(key, column))
            means.append(m); stds.append(s)
        means_by_metric[label] = np.asarray(means)
        stds_by_metric[label] = np.asarray(stds)
    for yi in range(len(MAP_LABELS)):
        lo = min(means_by_metric[m][yi] for m, _, _, _ in specs)
        hi = max(means_by_metric[m][yi] for m, _, _, _ in specs)
        ax.plot([lo, hi], [yi, yi], color=GRAY, linewidth=0.85, zorder=2)
    handles = []
    for label, column, color, marker in specs:
        means = means_by_metric[label]
        stds = stds_by_metric[label]
        ax.errorbar(
            means, y, xerr=stds, fmt="none", ecolor=color,
            elinewidth=0.55, capsize=1.25, capthick=0.55, zorder=3,
            alpha=0.9,
        )
        ax.plot(
            means, y, linestyle="none", marker=marker, markersize=4.0,
            markerfacecolor=color, markeredgecolor=SURFACE,
            markeredgewidth=0.5, zorder=4,
        )
        handles.append(Line2D(
            [0], [0], marker=marker, linestyle="None", markersize=4.0,
            markerfacecolor=color, markeredgecolor="none", label=label,
        ))
    ax.set_yticks(y, MAP_LABELS)
    ax.set_ylim(len(MAP_LABELS) - 0.45, -0.95)
    ax.set_xlim(0, 1.15)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Point-level error (m)")
    ax.legend(
        handles=handles, loc="upper center", ncol=3, frameon=False,
        handlelength=1.0, handletextpad=0.3, columnspacing=0.85,
        borderaxespad=0.1,
    )
    panel_title(
        ax, "f", "Error percentiles",
        "P50 / P90 / P95 of matched-point error; mean ± SD",
    )
    style(ax, grid_axis="x")


def save(fig, out_dir, stem):
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(out_dir / f"{stem}.{suffix}", dpi=300, facecolor=SURFACE)
    plt.close(fig)


def main():
    series, _ = load_data()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(5.16, 6.25))
    grid = fig.add_gridspec(
        3, 2, height_ratios=[1.0, 1.0, 1.0],
        left=0.105, right=0.985, bottom=0.070, top=0.955,
        wspace=0.42, hspace=0.62,
    )
    p_overall_error(fig.add_subplot(grid[0, 0]), series)
    p_completeness(fig.add_subplot(grid[0, 1]), series)
    p_category_ade(fig.add_subplot(grid[1, 0]), series)
    p_category_matchrate(fig.add_subplot(grid[1, 1]), series)
    p_round_scatter(fig.add_subplot(grid[2, 0]), series)
    p_error_percentiles(fig.add_subplot(grid[2, 1]), series)
    save(fig, OUT_DIR, "fig_all_trajectory")

    panels = [
        ("fig01_overall_error", p_overall_error, (4.3, 3.05)),
        ("fig02_completeness", p_completeness, (4.3, 3.15)),
        ("fig03_category_track_ade", p_category_ade, (4.3, 3.05)),
        ("fig04_category_matchrate", p_category_matchrate, (4.3, 3.05)),
        ("fig05_round_scatter", p_round_scatter, (4.3, 3.25)),
        ("fig06_error_percentiles", p_error_percentiles, (4.3, 3.15)),
    ]
    for stem, fn, size in panels:
        fig, ax = plt.subplots(figsize=size)
        fig.subplots_adjust(left=0.11, right=0.985, bottom=0.16, top=0.86)
        fn(ax, series)
        save(fig, OUT_DIR, stem)

    print(f"[fig2-1] saved combined + {len(panels)} panels to {OUT_DIR}")


if __name__ == "__main__":
    main()
