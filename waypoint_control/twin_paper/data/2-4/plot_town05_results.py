"""绘制 Town05 10 轮实验的轨迹级指标组图及每个独立子图。

只使用轨迹级指标（TrackADE、TrackFDE、CLEAR 之外的 Cov/MR/TMR 以及点级误差、
每条轨迹的 ADE/覆盖率等派生轨迹级指标），不包含 MOTA/HOTA/IDSW/FN/FP 等跟踪指标。
图表类型采用常规形式（哑铃图、ECDF、折线图、箱线图、分组柱状图、堆叠柱状图、
直方图），配色与论文图 2-5 保持一致（蓝色系）。

读取：
  data/Town05_metrics_summary.csv
  data/Town05_per_track_metrics.csv
  data/Town05_matched_points.csv
输出：
  figures/fig_all_town05.pdf / .png
  figures/fig01_... ~ fig08_... .pdf / .png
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
DATA_DIR = HERE / "data"
SUMMARY_CSV = DATA_DIR / "Town05_metrics_summary.csv"
PERTRACK_CSV = DATA_DIR / "Town05_per_track_metrics.csv"
MATCHED_CSV = DATA_DIR / "Town05_matched_points.csv"
OUT_DIR = HERE / "figures"


def style(ax, grid_axis: str | None = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.55)
    ax.tick_params(colors=INK2, length=2.0, width=0.55, pad=1.5)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)


def panel_title(ax, letter: str, text: str, subtitle: str | None = None) -> None:
    ax.set_title(f"({letter})  {text}", loc="left", color=INK,
                 fontsize=7.4, fontweight="semibold", pad=10 if subtitle else 3.5)
    if subtitle:
        ax.text(0.0, 1.015, subtitle, transform=ax.transAxes, color=INK2,
                fontsize=5.1, va="bottom", ha="left")


def load_data():
    with SUMMARY_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    data = {k: np.array([float(r[k]) for r in rows])
            for k in rows[0].keys() if k != "Seed"}
    data["Seeds"] = [int(r["Seed"].replace("seed_", "")) for r in rows]

    per_track = {}
    with PERTRACK_CSV.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            per_track.setdefault(int(r["Seed"]), []).append(
                (float(r["ADE_m"]), float(r["FDE_m"]), float(r["Coverage_pct"]))
            )
    for k in per_track:
        per_track[k] = np.asarray(per_track[k], dtype=float)

    matched = {}
    with MATCHED_CSV.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            matched.setdefault(int(r["Seed"]), []).append(
                (float(r["Time"]), float(r["Dist"]))
            )
    for k in matched:
        matched[k] = np.asarray(matched[k], dtype=float)
    return data, per_track, matched


# ---------------------------------------------------------------------------
# (a) TrackADE / TrackFDE 哑铃图
# ---------------------------------------------------------------------------
def panel_ade_fde(ax, data) -> None:
    order = np.argsort(data["TrackADE_m"])
    seeds = [data["Seeds"][i] for i in order]
    ade = data["TrackADE_m"][order]
    fde = data["TrackFDE_m"][order]
    y = np.arange(len(seeds))
    for yi, a, f in zip(y, ade, fde):
        ax.plot([a, f], [yi, yi], color=GRAY, linewidth=0.75, zorder=2)
    ax.scatter(ade, y, s=9, color=BLUE_MID, edgecolor=SURFACE,
               linewidth=0.55, zorder=3, label="TrackADE")
    ax.scatter(fde, y, s=9, color=BLUE_DARK, edgecolor=SURFACE,
               linewidth=0.55, zorder=4, label="TrackFDE")
    ax.set_yticks(y, [str(s) for s in seeds])
    ax.invert_yaxis()
    ax.set_ylim(len(seeds) - 0.45, -0.55)
    ax.set_xlim(0, max(float(fde.max()) * 1.18, 0.28))
    ax.set_xlabel("Trajectory error (m)")
    handles = [
        Line2D([0], [0], marker="o", linestyle="None", markersize=3.4,
               markerfacecolor=BLUE_MID, markeredgecolor="none", label="TrackADE"),
        Line2D([0], [0], marker="o", linestyle="None", markersize=3.4,
               markerfacecolor=BLUE_DARK, markeredgecolor="none", label="TrackFDE"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, -0.27),
              ncol=2, frameon=False, handlelength=0.8, handletextpad=0.3,
              columnspacing=1.0)
    panel_title(ax, "a", "Track ADE and FDE")
    style(ax, grid_axis="x")


# ---------------------------------------------------------------------------
# (b) 匹配点误差 ECDF
# ---------------------------------------------------------------------------
def panel_ecdf(ax, data, matched) -> None:
    all_d = np.concatenate([matched[s][:, 1] for s in data["Seeds"]])
    for seed in data["Seeds"]:
        d = np.sort(matched[seed][:, 1])
        y = np.arange(1, d.size + 1) / d.size
        ax.plot(d, y, color=BLUE_MID, linewidth=0.55, alpha=0.55, zorder=2)
    d = np.sort(all_d)
    y = np.arange(1, d.size + 1) / d.size
    ax.plot(d, y, color=BLUE_DARK, linewidth=1.25, zorder=4)
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.25, 0.50, 0.75, 1.0])
    ax.set_xlabel("Matched-point error (m)")
    ax.set_ylabel("Cumulative fraction")
    handles = [
        Line2D([0], [0], color=BLUE_DARK, linewidth=1.25, label="Pooled"),
        Line2D([0], [0], color=BLUE_MID, linewidth=0.8, label="Each run"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False,
              handlelength=1.1, handletextpad=0.4, borderaxespad=0.1)
    p50, p95 = np.percentile(all_d, [50, 95])
    beyond = 100.0 * float(np.mean(all_d > 0.5))
    panel_title(ax, "b", "Matched-point error ECDF",
                f"P50 {p50:.3f} m · P95 {p95:.3f} m; {beyond:.1f}% > 0.5 m")
    style(ax)


# ---------------------------------------------------------------------------
# (c) 匹配点误差随时间变化（中位数 + IQR）
# ---------------------------------------------------------------------------
def panel_error_time(ax, data, matched) -> None:
    times = np.arange(0.0, 25.0, 0.05)
    med, q25, q75 = [], [], []
    table = {s: matched[s] for s in data["Seeds"]}
    for t in times:
        vals = []
        for s in data["Seeds"]:
            arr = table[s]
            sel = arr[np.isclose(arr[:, 0], t)]
            if sel.size:
                vals.append(sel[:, 1])
        # 用所有匹配轨迹在各时间点上的误差分布
        if vals:
            v = np.concatenate(vals)
        else:
            v = np.array([])
        if v.size >= 5:
            med.append(np.median(v))
            q25.append(np.percentile(v, 25))
            q75.append(np.percentile(v, 75))
        else:
            med.append(np.nan)
            q25.append(np.nan)
            q75.append(np.nan)
    med = np.asarray(med); q25 = np.asarray(q25); q75 = np.asarray(q75)
    good = np.isfinite(med)
    ax.fill_between(times[good], q25[good], q75[good], color=BLUE_LIGHT,
                    linewidth=0, zorder=2, alpha=0.75)
    ax.plot(times[good], med[good], color=BLUE, linewidth=1.1, zorder=3)
    ax.set_xlim(0, 25)
    ax.set_ylim(0, 0.36)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Matched-point error (m)")
    handles = [
        Line2D([0], [0], color=BLUE, linewidth=1.1, label="Median"),
        Patch(facecolor=BLUE_LIGHT, edgecolor="none", label="IQR (Q25–Q75)"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=False,
              handlelength=1.0, handletextpad=0.35, borderaxespad=0.2)
    panel_title(ax, "c", "Error over time")
    style(ax)


# ---------------------------------------------------------------------------
# (d) 每轨迹 ADE 箱线图
# ---------------------------------------------------------------------------
def panel_track_ade_box(ax, data, per_track) -> None:
    seeds = data["Seeds"]
    values = [per_track[s][np.isfinite(per_track[s][:, 0]), 0] for s in seeds]
    pos = np.arange(1, len(seeds) + 1)
    box = ax.boxplot(values, positions=pos, widths=0.52, patch_artist=True,
                     showfliers=True, zorder=2,
                     flierprops=dict(marker="o", markersize=2.3,
                                     markerfacecolor="none",
                                     markeredgecolor=BLUE, markeredgewidth=0.45,
                                     alpha=0.65),
                     medianprops=dict(color=INK, linewidth=0.9),
                     whiskerprops=dict(color=AXIS, linewidth=0.55),
                     capprops=dict(color=AXIS, linewidth=0.55),
                     boxprops=dict(color=BLUE, linewidth=0.6))
    for patch in box["boxes"]:
        patch.set_facecolor(BLUE_LIGHT)
        patch.set_alpha(0.75)
        patch.set_edgecolor(BLUE)
    ax.set_xticks(pos, [str(s) for s in seeds])
    ax.tick_params(axis="x", labelrotation=45)
    ax.set_xlim(0.45, len(seeds) + 0.55)
    ax.set_ylim(0, 0.32)
    ax.set_xlabel("Seed")
    ax.set_ylabel("Per-track ADE (m)")
    panel_title(ax, "d", "Per-track ADE",
                "n = 559 tracks; 1 track at 0.415 m is above the axis")
    style(ax)


# ---------------------------------------------------------------------------
# (e) Coverage / MatchRate / TMR 分组条形图
# ---------------------------------------------------------------------------
def panel_coverage_bars(ax, data) -> None:
    seeds = data["Seeds"]
    y = np.arange(len(seeds))
    cov = data["Coverage_pct"]
    mr = data["MatchRate_pct"]
    tmr = data["TrackMatchRate_pct"]
    h = 0.25
    ax.barh(y - h, cov, height=h, color=BLUE_LIGHT, edgecolor="none",
            zorder=3, label="Coverage")
    ax.barh(y, mr, height=h, color=BLUE, edgecolor="none",
            zorder=3, label="MatchRate")
    ax.barh(y + h, tmr, height=h, color=BLUE_DARK, edgecolor="none",
            zorder=3, label="TMR")
    ax.set_yticks(y, [str(s) for s in seeds])
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Percent (%)")
    handles = [
        Patch(facecolor=BLUE_LIGHT, edgecolor="none", label="Coverage"),
        Patch(facecolor=BLUE, edgecolor="none", label="MatchRate"),
        Patch(facecolor=BLUE_DARK, edgecolor="none", label="TMR"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.46, -0.43),
              ncol=3, frameon=False, handlelength=0.9, handletextpad=0.3,
              columnspacing=0.8)
    panel_title(ax, "e", "Coverage, MatchRate and TMR")
    style(ax, grid_axis="x")


# ---------------------------------------------------------------------------
# (f) 匹配点 / 未匹配点堆叠条形图
# ---------------------------------------------------------------------------
def panel_points_stack(ax, data) -> None:
    seeds = data["Seeds"]
    matched = data["MatchedPoints"]
    total = data["TotalPoints"]
    unmatched = total - matched
    y = np.arange(len(seeds))
    ax.barh(y, matched, height=0.62, color=BLUE, edgecolor=SURFACE,
            linewidth=1.0, zorder=3, label="Matched")
    ax.barh(y, unmatched, left=matched, height=0.62, color=BLUE_LIGHT,
            edgecolor=SURFACE, linewidth=1.0, zorder=3, label="Unmatched")
    ax.set_yticks(y, [str(s) for s in seeds])
    ax.invert_yaxis()
    ax.set_xlim(0, float(total.max()) * 1.06)
    ax.set_xlabel("Trajectory points")
    handles = [
        Patch(facecolor=BLUE, edgecolor="none", label="Matched"),
        Patch(facecolor=BLUE_LIGHT, edgecolor="none", label="Unmatched"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.46, -0.43),
              ncol=2, frameon=False, handlelength=0.9, handletextpad=0.3,
              columnspacing=0.9)
    panel_title(ax, "f", "Matched vs unmatched")
    style(ax, grid_axis="x")


# ---------------------------------------------------------------------------
# (g) 每轨迹覆盖率直方图
# ---------------------------------------------------------------------------
def panel_coverage_hist(ax, data, per_track) -> None:
    vals = np.concatenate([per_track[s][:, 2] for s in data["Seeds"]])
    vals = vals[np.isfinite(vals)]
    bins = np.arange(0, 101, 10)
    counts, edges = np.histogram(vals, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    ax.bar(centers, counts, width=8.0, color=BLUE, edgecolor=SURFACE,
           linewidth=0.9, zorder=3)
    ax.axvline(80, color=INK2, linewidth=0.65, zorder=4)
    ax.text(2.0, counts.max() * 0.96, "TMR threshold = 80%", color=INK2,
            fontsize=5.1, va="top", ha="left")
    ax.text(centers[-1], counts[-1] + counts.max() * 0.035, f"{counts[-1]}",
            ha="center", va="bottom", fontsize=5.1, color=INK2)
    ax.set_xlim(0, 106)
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Per-track coverage (%)")
    ax.set_ylabel("Number of tracks")
    n_ge80 = int(np.sum(vals >= 80))
    panel_title(ax, "g", "Per-track coverage",
                f"n = {vals.size} tracks; {n_ge80} tracks with coverage ≥ 80%")
    style(ax)


# ---------------------------------------------------------------------------
# (h) 点级误差百分位数（P50/P90/P95）
# ---------------------------------------------------------------------------
def panel_error_percentiles(ax, data) -> None:
    seeds = data["Seeds"]
    x = np.arange(len(seeds))
    series = [
        ("P50_m", "P50", BLUE_MID, "o", 3.1),
        ("P90_m", "P90", BLUE, "s", 3.1),
        ("P95_m", "P95", BLUE_DARK, "^", 3.6),
    ]
    for key, label, color, marker, size in series:
        y = data[key]
        ax.plot(x, y, color=color, linewidth=1.05, marker=marker,
                markersize=size, markerfacecolor=color,
                markeredgecolor=SURFACE, markeredgewidth=0.55, zorder=3,
                clip_on=False)
        ax.text(x[-1] + 0.28, y[-1], label, color=INK, fontsize=5.5,
                va="center", ha="left", clip_on=False, fontweight="semibold")
    ax.set_xlim(-0.45, x.size + 0.50)
    ax.set_ylim(0, 0.32)
    ax.set_xticks(x, [str(s) for s in seeds])
    ax.tick_params(axis="x", labelrotation=45)
    ax.set_xlabel("Seed")
    ax.set_ylabel("Point-level error (m)")
    panel_title(ax, "h", "Error percentiles")
    style(ax)


def save(fig, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.pdf", dpi=300, facecolor=SURFACE)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, facecolor=SURFACE)
    plt.close(fig)


def main() -> int:
    data, per_track, matched = load_data()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 清理旧版图片（旧版含跟踪指标）
    for p in list(OUT_DIR.glob("fig*.pdf")) + list(OUT_DIR.glob("fig*.png")):
        p.unlink()

    # 总组图：4 行 x 2 列
    fig = plt.figure(figsize=(5.16, 7.55))
    grid = fig.add_gridspec(
        4, 2, height_ratios=[1.28, 1.26, 1.22, 1.28],
        left=0.105, right=0.985, bottom=0.075, top=0.965,
        wspace=0.43, hspace=0.66,
    )
    panel_ade_fde(fig.add_subplot(grid[0, 0]), data)
    panel_ecdf(fig.add_subplot(grid[0, 1]), data, matched)
    panel_error_time(fig.add_subplot(grid[1, 0]), data, matched)
    panel_track_ade_box(fig.add_subplot(grid[1, 1]), data, per_track)
    panel_coverage_bars(fig.add_subplot(grid[2, 0]), data)
    panel_points_stack(fig.add_subplot(grid[2, 1]), data)
    panel_coverage_hist(fig.add_subplot(grid[3, 0]), data, per_track)
    panel_error_percentiles(fig.add_subplot(grid[3, 1]), data)
    save(fig, "fig_all_town05")

    # 独立子图
    individual = [
        ("fig01_trackade_fde", lambda ax: panel_ade_fde(ax, data),
         (4.3, 3.30), dict(left=0.115, right=0.985, top=0.89, bottom=0.32)),
        ("fig02_error_ecdf", lambda ax: panel_ecdf(ax, data, matched),
         (4.3, 3.05), dict(left=0.115, right=0.985, top=0.86, bottom=0.22)),
        ("fig03_error_over_time", lambda ax: panel_error_time(ax, data, matched),
         (4.3, 3.05), dict(left=0.115, right=0.985, top=0.88, bottom=0.22)),
        ("fig04_pertrack_ade_box", lambda ax: panel_track_ade_box(ax, data, per_track),
         (4.3, 3.15), dict(left=0.115, right=0.985, top=0.85, bottom=0.25)),
        ("fig05_coverage_bars", lambda ax: panel_coverage_bars(ax, data),
         (4.3, 3.35), dict(left=0.115, right=0.985, top=0.88, bottom=0.34)),
        ("fig06_points_stack", lambda ax: panel_points_stack(ax, data),
         (4.3, 3.35), dict(left=0.115, right=0.985, top=0.88, bottom=0.34)),
        ("fig07_coverage_hist", lambda ax: panel_coverage_hist(ax, data, per_track),
         (4.3, 3.05), dict(left=0.115, right=0.985, top=0.86, bottom=0.22)),
        ("fig08_error_percentiles", lambda ax: panel_error_percentiles(ax, data),
         (4.3, 3.05), dict(left=0.115, right=0.985, top=0.88, bottom=0.25)),
    ]
    for stem, fn, size, adj in individual:
        fig, ax = plt.subplots(figsize=size)
        fig.subplots_adjust(**adj)
        fn(ax)
        save(fig, stem)
    print(f"[town05] saved composite + {len(individual)} individual trajectory panels to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
