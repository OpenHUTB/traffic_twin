"""绘制论文 2.2 节四图回收基线实验的路口内跟踪指标图与各子图。

读取：
  data/recollect_tracking_metrics_summary.csv  (4 图 × 10 轮 × 5 路口 = 200 行)
输出：
  figures/fig_all_tracking.pdf / .png               (8 面板总组图)
  figures/fig01_tracking_metrics.pdf / .png        ~
  figures/fig08_tp_histogram.pdf / .png            (独立子图)

指标口径：
  - MOTA/MOTP/IDS/FN/FP/TP、MT/PT/ML、Recall/Precision/FTR/Fragmentations
    按 tf/trackCLEARMetrics.m 与 evaluateCLEARMOT 口径；
  - HOTA/DetA/AssA/LocA 按 evaluateHOTA 口径。
配色、字体与论文图 2-4 / 2-5 保持一致（蓝色系）。
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FormatStrFormatter, MaxNLocator  # noqa: E402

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

BLUE_SEQ = LinearSegmentedColormap.from_list(
    "house_blue_seq",
    ["#f3f8ff", BLUE_LIGHT, BLUE_MID, BLUE, BLUE_DARK],
)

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
DATA_CSV = HERE / "data" / "recollect_tracking_metrics_summary.csv"
OUT_DIR = HERE / "figures"

MAP_ORDER = [
    ("Town01", "Town01"),
    ("Town10HD_Opt", "Town10"),
    ("HutbCarlaCity", "Hutb"),
    ("baidutest2test", "Zhongdian"),
]
MAP_LABELS = [label for _, label in MAP_ORDER]
MAP_KEYS = [key for key, _ in MAP_ORDER]

COLUMN_MAP = []
for prefix in ("veh", "per"):
    for old, new in (
        ("mota", "MOTA_pct"), ("motp", "MOTP_pct"), ("ids", "IDS"),
        ("fn", "FN"), ("fp", "FP"), ("tp", "TP"),
        ("hota", "HOTA_pct"), ("deta", "DetA_pct"), ("assa", "AssA_pct"),
        ("loca", "LocA_pct"), ("mt_pct", "MT_pct"), ("pt_pct", "PT_pct"),
        ("ml_pct", "ML_pct"), ("recall_pct", "Recall_pct"),
        ("precision_pct", "Precision_pct"), ("ftr", "FTR"), ("frag", "Fragmentations"),
    ):
        COLUMN_MAP.append((f"{prefix}_{old}", f"{prefix}_{new}"))


def load_data():
    track = {}
    with DATA_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mp = row["map"]
            for old, new in COLUMN_MAP:
                text = str(row.get(new, "")).strip()
                if text == "" or text.lower() == "nan":
                    val = np.nan
                else:
                    val = float(text)
                track.setdefault((mp, old), []).append(val)
    return {k: np.asarray(v, dtype=float) for k, v in track.items()}


def save(fig, out_dir, stem):
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(out_dir / f"{stem}.{suffix}", dpi=300, facecolor=SURFACE)
    plt.close(fig)


def finite_mean(values):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size else float("nan")

def mean_std(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    return mean, std

def nice_step(span, target=4):
    if span <= 0:
        return 1.0
    raw = span / max(target, 1)
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return float(m * mag)
    return float(10 * mag)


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
    subtitle=None, ylim=None, yticks=None, legend_ncol=None,
    bar_width=0.26, legend_loc="upper center",
):
    x = np.arange(len(groups), dtype=float)
    n = len(series)
    if legend_ncol is None:
        legend_ncol = n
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
    if ylim is None:
        top = max(float(np.max(m + s)) for _, m, s, _ in series)
        ylim = (0.0, top * 1.28)
    ax.set_ylim(*ylim)
    if yticks is not None:
        ax.set_yticks(yticks)
    ax.set_ylabel(ylabel)
    ax.legend(
        handles=handles, loc=legend_loc, ncol=legend_ncol, frameon=False,
        handlelength=0.9, handletextpad=0.3, columnspacing=0.85,
        borderaxespad=0.15,
    )
    panel_title(ax, letter, title, subtitle)
    style(ax, grid_axis="y")

def heatmap_panel(
    ax, matrix, row_labels, col_labels, letter, title, subtitle,
    cbar_label, annotate=False, fmt="{:.1f}", text_size=4.8,
    vmin=None, vmax=None,
):
    im = ax.imshow(
        np.asarray(matrix, dtype=float), aspect="auto", cmap=BLUE_SEQ,
        vmin=vmin, vmax=vmax, interpolation="nearest",
    )
    rows, cols = matrix.shape
    ax.set_xticks(np.arange(cols), col_labels)
    ax.set_yticks(np.arange(rows), row_labels)
    ax.tick_params(colors=INK2, length=0, pad=1.5, labelsize=5.4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=0.65)
    ax.tick_params(which="minor", length=0)
    if rows == 8:
        ax.axhline(3.5, color=SURFACE, linewidth=1.6, zorder=5)
    if annotate:
        arr = np.asarray(matrix, dtype=float)
        lo = np.nanmin(arr) if vmin is None else vmin
        hi = np.nanmax(arr) if vmax is None else vmax
        span = max(hi - lo, 1e-9)
        for r in range(rows):
            for c in range(cols):
                v = arr[r, c]
                frac = (v - lo) / span
                ax.text(
                    c, r, fmt.format(v), ha="center", va="center",
                    fontsize=text_size,
                    color=SURFACE if frac > 0.62 else INK,
                )
    pos = ax.get_position()
    ax_w = pos.width * 0.82
    ax.set_position([pos.x0, pos.y0, ax_w, pos.height])
    cax = ax.figure.add_axes([
        pos.x0 + ax_w + pos.width * 0.015,
        pos.y0 + pos.height * 0.06,
        pos.width * 0.032,
        pos.height * 0.88,
    ])
    cbar = ax.figure.colorbar(im, cax=cax)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(
        colors=INK2, length=1.5, width=0.45, labelsize=4.9, pad=1.0,
    )
    cbar.locator = MaxNLocator(nbins=4)
    cbar.formatter = FormatStrFormatter(
        "%.2f" if cbar_label == "Track-ADE (m)" else "%.0f"
    )
    cbar.update_ticks()
    cbar.set_label(cbar_label, color=INK2, fontsize=5.2, labelpad=2.0)
    panel_title(ax, letter, title, subtitle)

def track_series(track, col, scale=1.0):
    means, stds = [], []
    for key in MAP_KEYS:
        vals = track[(key, col)] * scale
        m, s = mean_std(vals)
        means.append(m)
        stds.append(s)
    return np.asarray(means), np.asarray(stds)


def p22_tracking_combined(ax, track):
    """MOTA / MOTP / HOTA 合并在一张图中，颜色区分 V/P，线型区分指标。"""
    specs = [
        ("MOTA", "-", "o", "veh_mota", "per_mota"),
        ("MOTP", "--", "s", "veh_motp", "per_motp"),
        ("HOTA", "-.", "^", "veh_hota", "per_hota"),
    ]
    x = np.arange(len(MAP_LABELS), dtype=float)
    handles = []
    for metric, ls, marker, vcol, pcol in specs:
        for cat, prefix, color in (
            ("V", "veh", BLUE_DARK),
            ("P", "per", BLUE_MID),
        ):
            col = vcol if prefix == "veh" else pcol
            means = np.asarray(
                [finite_mean(track[(key, col)]) for key in MAP_KEYS]
            )
            ax.plot(
                x, means, color=color, linestyle=ls, linewidth=1.05,
                marker=marker, markersize=2.9, markerfacecolor=color,
                markeredgecolor=SURFACE, markeredgewidth=0.35, zorder=3,
            )
            handles.append(Line2D(
                [0], [0], color=color, linestyle=ls, linewidth=1.05,
                marker=marker, markersize=2.9, markerfacecolor=color,
                markeredgecolor=SURFACE, markeredgewidth=0.35,
                label=f"{cat} {metric}",
            ))
    ax.set_xticks(x, MAP_LABELS)
    ax.set_xlim(-0.35, len(MAP_LABELS) - 0.65)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Percent (%)")
    ax.legend(
        handles=handles, loc="upper center", ncol=3, frameon=False,
        handlelength=1.6, handletextpad=0.25, columnspacing=0.55,
        borderaxespad=0.1, fontsize=4.7,
    )
    panel_title(
        ax, "a", "Tracking metrics",
        "mean over 50 junction-runs",
    )
    style(ax, grid_axis="y")

def p22_hota_components(ax, track):
    """HOTA 分量矩阵：行=Vehicle/Person × 四图，列=DetA/AssA/LocA。"""
    matrix = np.zeros((8, 3), dtype=float)
    for i, key in enumerate(MAP_KEYS):
        for j, prefix in enumerate(("veh", "per")):
            row = i + 4 * j
            for k, comp in enumerate(("deta", "assa", "loca")):
                matrix[row, k] = finite_mean(track[(key, f"{prefix}_{comp}")])
    row_labels = [f"V {m}" for m in MAP_LABELS] + [
        f"P {m}" for m in MAP_LABELS
    ]
    heatmap_panel(
        ax, matrix, row_labels, ["DetA", "AssA", "LocA"],
        letter="b", title="HOTA components",
        subtitle="mean over 50 junction-runs (%)",
        cbar_label="Percent (%)", annotate=True, fmt="{:.1f}",
        text_size=5.4, vmin=0.0, vmax=100.0,
    )

def p22_mt_pt_ml_stacked(ax, track):
    """MT / PT / ML 100% 堆叠条形图：每个地图 Vehicle/Person 各一条。"""
    metrics = [
        ("MT", "_mt_pct", BLUE_DARK),
        ("PT", "_pt_pct", BLUE_MID),
        ("ML", "_ml_pct", BLUE_LIGHT),
    ]
    row_labels = []
    rows = []
    for key, label in zip(MAP_KEYS, MAP_LABELS):
        for prefix, tag in (("veh", "V"), ("per", "P")):
            vals = []
            for _, suffix, _ in metrics:
                m, _ = mean_std(track[(key, f"{prefix}{suffix}")])
                vals.append(m)
            row_labels.append(f"{tag} {label}")
            rows.append(vals)
    rows = np.asarray(rows, dtype=float)
    y = np.arange(len(row_labels), dtype=float)
    left = np.zeros(len(row_labels), dtype=float)
    handles = []
    for k, (name, _, color) in enumerate(metrics):
        ax.barh(
            y, rows[:, k], left=left, height=0.64, color=color,
            edgecolor=SURFACE, linewidth=0.35, zorder=3,
        )
        left += rows[:, k]
        handles.append(Patch(facecolor=color, edgecolor="none", label=name))
    ax.set_yticks(y, row_labels)
    ax.set_ylim(len(row_labels) - 0.45, -1.15)
    ax.set_xlim(0, 105)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Percent (%)")
    ax.legend(
        handles=handles, loc="upper center", ncol=3, frameon=False,
        handlelength=0.9, handletextpad=0.3, columnspacing=0.85,
        borderaxespad=0.1,
    )
    panel_title(
        ax, "c", "MT / PT / ML",
        "mean over 50 junction-runs",
    )
    style(ax, grid_axis="x")

def p22_fp_fn_dual_axis(ax, track):
    """双轴混合图：柱=FP（Vehicle/Person，左轴），折线=FN（右轴）。"""
    x = np.arange(len(MAP_LABELS), dtype=float)
    fp_v = np.asarray([finite_mean(track[(k, "veh_fp")]) for k in MAP_KEYS])
    fp_p = np.asarray([finite_mean(track[(k, "per_fp")]) for k in MAP_KEYS])
    fn_v = np.asarray([finite_mean(track[(k, "veh_fn")]) for k in MAP_KEYS])
    fn_p = np.asarray([finite_mean(track[(k, "per_fn")]) for k in MAP_KEYS])

    ax.bar(
        x - 0.18, fp_v, width=0.32, color=BLUE_DARK, alpha=0.88,
        edgecolor="none", zorder=3,
    )
    ax.bar(
        x + 0.18, fp_p, width=0.32, color=BLUE_MID, alpha=0.88,
        edgecolor="none", zorder=3,
    )
    ax.set_xticks(x, MAP_LABELS)
    ax.set_xlim(-0.55, len(MAP_LABELS) - 0.45)
    top_l = math.ceil(max(np.nanmax(fp_v), np.nanmax(fp_p)) * 1.45 / 500.0) * 500.0
    ax.set_ylim(0, top_l)
    ax.set_ylabel("FP per run")
    style(ax, grid_axis="y")

    ax2 = ax.twinx()
    ax2.plot(
        x, fn_v, color=BLUE_DARK, linestyle="-", linewidth=1.05,
        marker="o", markersize=3.0, markerfacecolor=BLUE_DARK,
        markeredgecolor=SURFACE, markeredgewidth=0.35, zorder=6,
    )
    ax2.plot(
        x, fn_p, color=BLUE_MID, linestyle="-", linewidth=1.05,
        marker="s", markersize=3.0, markerfacecolor=BLUE_MID,
        markeredgecolor=SURFACE, markeredgewidth=0.35, zorder=6,
    )
    top_r = math.ceil(max(np.nanmax(fn_v), np.nanmax(fn_p)) * 1.45 / 500.0) * 500.0
    ax2.set_ylim(0, top_r)
    ax2.set_ylabel("FN per run")
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color(AXIS)
    ax2.spines["right"].set_linewidth(0.55)
    ax2.tick_params(colors=INK2, length=2.0, width=0.55, pad=1.5)
    ax2.grid(False)

    handles = [
        Patch(facecolor=BLUE_DARK, alpha=0.88, edgecolor="none",
              label="Veh FP"),
        Patch(facecolor=BLUE_MID, alpha=0.88, edgecolor="none",
              label="Per FP"),
        Line2D([0], [0], color=BLUE_DARK, linewidth=1.05, marker="o",
               markersize=3.0, markerfacecolor=BLUE_DARK,
               markeredgecolor="none", label="Veh FN"),
        Line2D([0], [0], color=BLUE_MID, linewidth=1.05, marker="s",
               markersize=3.0, markerfacecolor=BLUE_MID,
               markeredgecolor="none", label="Per FN"),
    ]
    ax.legend(
        handles=handles, loc="upper center", ncol=2, frameon=False,
        handlelength=1.15, handletextpad=0.25, columnspacing=0.55,
        borderaxespad=0.1, fontsize=4.7,
    )
    panel_title(
        ax, "d", "FP and FN",
        "bars: FP (left); lines: FN (right); 50 runs",
    )

def p22_recall_precision_dot(ax, track):
    """Recall 与 Precision 的横向点误差图（V/P 同图）。"""
    specs = [
        ("V Recall", "veh_recall_pct", BLUE_DARK, "o", -0.24),
        ("P Recall", "per_recall_pct", BLUE_MID, "o", -0.08),
        ("V Precision", "veh_precision_pct", BLUE_DARK, "s", 0.08),
        ("P Precision", "per_precision_pct", BLUE_MID, "s", 0.24),
    ]
    y = np.arange(len(MAP_LABELS), dtype=float)
    handles = []
    for label, col, color, marker, offset in specs:
        means = []
        stds = []
        for key in MAP_KEYS:
            m, s = mean_std(track[(key, col)])
            means.append(m)
            stds.append(s)
        means = np.asarray(means)
        stds = np.asarray(stds)
        yy = y + offset
        ax.errorbar(
            means, yy, xerr=stds, fmt="none", ecolor=color,
            elinewidth=0.55, capsize=1.25, capthick=0.55, zorder=3,
            alpha=0.95,
        )
        ax.plot(
            means, yy, linestyle="none", marker=marker, markersize=3.7,
            markerfacecolor=color, markeredgecolor=SURFACE,
            markeredgewidth=0.45, zorder=4,
        )
        handles.append(Line2D(
            [0], [0], marker=marker, linestyle="None", markersize=3.7,
            markerfacecolor=color, markeredgecolor="none", label=label,
        ))
    ax.set_yticks(y, MAP_LABELS)
    ax.set_ylim(len(MAP_LABELS) - 0.45, -1.15)
    ax.set_xlim(45, 102)
    ax.set_xticks([50, 60, 70, 80, 90, 100])
    ax.set_xlabel("Percent (%)")
    ax.legend(
        handles=handles, loc="upper center", ncol=2, frameon=False,
        handlelength=1.0, handletextpad=0.25, columnspacing=0.75,
        borderaxespad=0.1, fontsize=4.8,
    )
    panel_title(
        ax, "e", "Recall and Precision",
        "mean ± SD over 50 junction-runs",
    )
    style(ax, grid_axis="x")

def p22_ftr_bars(ax, track):
    mean_v, std_v = track_series(track, "veh_ftr")
    mean_p, std_p = track_series(track, "per_ftr")
    grouped_bars(
        ax, MAP_LABELS,
        [
            ("Vehicle", mean_v, std_v, BLUE_DARK),
            ("Person", mean_p, std_p, BLUE_MID),
        ],
        ylabel="False tracks per frame",
        letter="f", title="False track rate",
        subtitle="mean ± SD over 50 junction-runs",
    )

def p22_ids_frag_dual_axis(ax, track):
    """双轴混合图：柱=ID switches（左轴），折线=Fragmentations（右轴）。"""
    x = np.arange(len(MAP_LABELS), dtype=float)
    ids_v = np.asarray([finite_mean(track[(k, "veh_ids")]) for k in MAP_KEYS])
    ids_p = np.asarray([finite_mean(track[(k, "per_ids")]) for k in MAP_KEYS])
    fr_v = np.asarray([finite_mean(track[(k, "veh_frag")]) for k in MAP_KEYS])
    fr_p = np.asarray([finite_mean(track[(k, "per_frag")]) for k in MAP_KEYS])

    ax.bar(
        x - 0.18, ids_v, width=0.32, color=BLUE_DARK, alpha=0.88,
        edgecolor="none", zorder=3,
    )
    ax.bar(
        x + 0.18, ids_p, width=0.32, color=BLUE_MID, alpha=0.88,
        edgecolor="none", zorder=3,
    )
    ax.set_xticks(x, MAP_LABELS)
    ax.set_xlim(-0.55, len(MAP_LABELS) - 0.45)
    top_l = math.ceil(max(np.nanmax(ids_v), np.nanmax(ids_p)) * 1.45 / 20.0) * 20.0
    ax.set_ylim(0, top_l)
    ax.set_ylabel("ID switches per run")
    style(ax, grid_axis="y")

    ax2 = ax.twinx()
    ax2.plot(
        x, fr_v, color=BLUE_DARK, linestyle="-", linewidth=1.05,
        marker="o", markersize=3.0, markerfacecolor=BLUE_DARK,
        markeredgecolor=SURFACE, markeredgewidth=0.35, zorder=6,
    )
    ax2.plot(
        x, fr_p, color=BLUE_MID, linestyle="-", linewidth=1.05,
        marker="s", markersize=3.0, markerfacecolor=BLUE_MID,
        markeredgecolor=SURFACE, markeredgewidth=0.35, zorder=6,
    )
    top_r = math.ceil(max(np.nanmax(fr_v), np.nanmax(fr_p)) * 1.45 / 20.0) * 20.0
    ax2.set_ylim(0, top_r)
    ax2.set_ylabel("Fragmentations per run")
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color(AXIS)
    ax2.spines["right"].set_linewidth(0.55)
    ax2.tick_params(colors=INK2, length=2.0, width=0.55, pad=1.5)
    ax2.grid(False)

    handles = [
        Patch(facecolor=BLUE_DARK, alpha=0.88, edgecolor="none",
              label="Veh IDS"),
        Patch(facecolor=BLUE_MID, alpha=0.88, edgecolor="none",
              label="Per IDS"),
        Line2D([0], [0], color=BLUE_DARK, linewidth=1.05, marker="o",
               markersize=3.0, markerfacecolor=BLUE_DARK,
               markeredgecolor="none", label="Veh Frag"),
        Line2D([0], [0], color=BLUE_MID, linewidth=1.05, marker="s",
               markersize=3.0, markerfacecolor=BLUE_MID,
               markeredgecolor="none", label="Per Frag"),
    ]
    ax.legend(
        handles=handles, loc="upper center", ncol=2, frameon=False,
        handlelength=1.15, handletextpad=0.25, columnspacing=0.55,
        borderaxespad=0.1, fontsize=4.7,
    )
    panel_title(
        ax, "g", "IDS and Fragmentations",
        "bars: IDS (left); lines: Frag (right); 50 runs",
    )

def p22_tp_hist(ax, track):
    veh = np.concatenate([track[(k, "veh_tp")] for k in MAP_KEYS])
    per = np.concatenate([track[(k, "per_tp")] for k in MAP_KEYS])
    veh = veh[np.isfinite(veh)]
    per = per[np.isfinite(per)]
    bins = np.linspace(0, 10000, 21)
    ax.hist(
        veh, bins=bins, color=BLUE_DARK, alpha=0.55, edgecolor=SURFACE,
        linewidth=0.4, label="Vehicle", zorder=3,
    )
    ax.hist(
        per, bins=bins, color=BLUE_MID, alpha=0.62, edgecolor=SURFACE,
        linewidth=0.4, label="Person", zorder=4,
    )
    ax.set_xlim(0, 10000)
    ax.set_xticks([0, 2000, 4000, 6000, 8000, 10000])
    ax.set_xlabel("True positives per run")
    ax.set_ylabel("Number of junction-runs")
    ax.legend(
        loc="upper right", frameon=False, handlelength=0.9,
        handletextpad=0.3, borderaxespad=0.15,
    )
    panel_title(
        ax, "h", "TP distribution",
        "200 junction-runs per category",
    )
    style(ax, grid_axis="y")

def main():
    track = load_data()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(5.16, 7.55))
    grid = fig.add_gridspec(
        4, 2, height_ratios=[1.0, 1.0, 1.0, 1.0],
        left=0.115, right=0.925, bottom=0.068, top=0.965,
        wspace=0.46, hspace=0.64,
    )
    p22_tracking_combined(fig.add_subplot(grid[0, 0]), track)
    p22_hota_components(fig.add_subplot(grid[0, 1]), track)
    p22_mt_pt_ml_stacked(fig.add_subplot(grid[1, 0]), track)
    p22_fp_fn_dual_axis(fig.add_subplot(grid[1, 1]), track)
    p22_recall_precision_dot(fig.add_subplot(grid[2, 0]), track)
    p22_ftr_bars(fig.add_subplot(grid[2, 1]), track)
    p22_ids_frag_dual_axis(fig.add_subplot(grid[3, 0]), track)
    p22_tp_hist(fig.add_subplot(grid[3, 1]), track)
    save(fig, OUT_DIR, "fig_all_tracking")

    panels = [
        ("fig01_tracking_metrics", p22_tracking_combined, (4.3, 3.15)),
        ("fig02_hota_components", p22_hota_components, (4.3, 3.25)),
        ("fig03_mt_pt_ml_stacked", p22_mt_pt_ml_stacked, (4.3, 3.35)),
        ("fig04_fp_fn_dual_axis", p22_fp_fn_dual_axis, (4.3, 3.25)),
        ("fig05_recall_precision_dot", p22_recall_precision_dot, (4.3, 3.15)),
        ("fig06_false_track_rate", p22_ftr_bars, (4.3, 3.05)),
        ("fig07_ids_fragmentation", p22_ids_frag_dual_axis, (4.3, 3.25)),
        ("fig08_tp_histogram", p22_tp_hist, (4.3, 3.05)),
    ]
    for stem, fn, size in panels:
        fig, ax = plt.subplots(figsize=size)
        right_margin = 0.82 if stem in (
            "fig04_fp_fn_dual_axis", "fig07_ids_fragmentation"
        ) else 0.985
        fig.subplots_adjust(left=0.12, right=right_margin, bottom=0.16, top=0.86)
        fn(ax, track)
        save(fig, OUT_DIR, stem)

    print(f"[fig2-2] saved combined + {len(panels)} panels to {OUT_DIR}")


if __name__ == "__main__":
    main()
