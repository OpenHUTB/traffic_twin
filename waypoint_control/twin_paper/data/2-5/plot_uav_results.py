"""绘制论文 2.5 节无人机分支的 10 轮实验指标图与总组图。

读取：
  data/uav_metrics_summary.csv  (10 轮最终指标)
  data/replay_errors.csv        (10 轮每步复现跟踪误差)
  assets/flow_diagram.png       (总图 (a) 流程图)
输出：
  figures/panels/fig01_ade_strip.pdf/.png
  figures/panels/fig03_max_box.pdf/.png
  figures/panels/fig04_fde_dumbbell.pdf/.png
  figures/panels/fig07_observed_stack.pdf/.png
  figures/panels/fig08_2d_lollipop.pdf/.png
  figures/panels/fig09_replay_ecdf.pdf/.png
  figures/fig_all_uav.pdf/.png  (论文图 2-5 总组图)
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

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
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
ASSET_DIR = HERE / "assets"
OUT_DIR = HERE / "figures"
PANEL_DIR = OUT_DIR / "panels"


def style_axes(ax, grid_axis: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK2, length=3, width=0.8)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def add_title(ax, title: str, subtitle: str | None = None) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=11,
                 fontweight="semibold", pad=26 if subtitle else 8)
    if subtitle:
        ax.text(0.0, 1.012, subtitle, transform=ax.transAxes,
                color=INK2, fontsize=8.5, va="bottom", ha="left")


def save(fig, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{suffix}", dpi=300,
                    bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def run_labels(runs: list[dict]) -> list[str]:
    return [f"S{int(run['seed']):02d}" for run in runs]


def load_runs(path: Path) -> list[dict]:
    runs = []
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            runs.append({
                "name": r["run"],
                "seed": int(r["seed"]),
                "ade": float(r["ade_m"]),
                "fde": float(r["fde_m"]),
                "max_error": float(r["max_error_m"]),
                "track_length": int(r["track_length"]),
                "observed_frames": int(r["observed_frames"]),
                "image_center_mean_px": float(r["image_center_mean_px"]),
            })
    return sorted(runs, key=lambda run: run["seed"])


# ---------------------------------------------------------------------------
# 单图：与论文图 2-5 的原面板一致
# ---------------------------------------------------------------------------
def fig_ade_strip(runs: list[dict], out_dir: Path) -> None:
    values = np.asarray([run["ade"] for run in runs], dtype=float)
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1))
    x = np.arange(len(values))

    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.axhspan(mean - std, mean + std, color=BLUE, alpha=0.10, linewidth=0)
    ax.hlines(mean, -0.5, len(values) - 0.5, color=INK, linewidth=1.1,
              zorder=3)
    ax.scatter(x, values, s=30, color=BLUE, edgecolor=SURFACE,
               linewidth=1.2, zorder=4)
    ax.set_xticks(x, run_labels(runs))
    ax.set_xlim(-0.6, len(values) - 0.4)
    ax.set_xlabel("Run (seed)")
    ax.set_ylabel("ADE (m)")
    add_title(ax, "Average displacement error per run",
              f"mean {mean:.3f} m   SD {std:.3f} m   n={len(values)}")
    style_axes(ax)
    worst = int(np.argmax(values))
    ax.annotate(f"{values[worst]:.3f} m", (x[worst], values[worst]),
                xytext=(9, 0), textcoords="offset points",
                ha="left", va="center", fontsize=8.5, color=INK2)
    save(fig, out_dir, "fig01_ade_strip")


def fig_max_box(runs: list[dict], out_dir: Path) -> None:
    values = np.asarray([run["max_error"] for run in runs], dtype=float)
    rng = np.random.default_rng(7)
    jitter = rng.uniform(-0.11, 0.11, size=values.size)

    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    box = ax.boxplot(values, positions=[1.0], widths=0.32, patch_artist=True,
                     showfliers=False, zorder=2)
    for patch in box["boxes"]:
        patch.set_facecolor(BLUE)
        patch.set_alpha(0.12)
        patch.set_edgecolor(BLUE)
        patch.set_linewidth(1.1)
    for key in ("whiskers", "caps"):
        for line in box[key]:
            line.set_color(AXIS)
            line.set_linewidth(0.9)
    for line in box["medians"]:
        line.set_color(INK)
        line.set_linewidth(1.4)
    ax.scatter(np.ones_like(values) + jitter, values, s=28, color=BLUE,
               edgecolor=SURFACE, linewidth=1.2, zorder=4)
    ax.set_xticks([1.0], ["10 runs"])
    ax.set_xlim(0.55, 1.45)
    ax.set_ylabel("Max error (m)")
    add_title(ax, "Worst-case error across runs",
              f"box = quartiles; dots = individual runs; n=10; "
              f"max {np.max(values):.3f} m")
    style_axes(ax)
    save(fig, out_dir, "fig03_max_box")


def fig_fde_dumbbell(runs: list[dict], out_dir: Path) -> None:
    order = np.argsort([run["fde"] for run in runs])
    ordered = [runs[index] for index in order]
    ade = np.asarray([run["ade"] for run in ordered], dtype=float)
    fde = np.asarray([run["fde"] for run in ordered], dtype=float)
    y = np.arange(len(ordered))

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for yi, start, end in zip(y, ade, fde):
        ax.plot([start, end], [yi, yi], color=GRAY, linewidth=1.4,
                zorder=2, solid_capstyle="round")
    ax.scatter(ade, y, s=34, color=BLUE_MID, edgecolor=SURFACE,
               linewidth=1.2, label="ADE", zorder=3)
    ax.scatter(fde, y, s=34, color=BLUE_DARK, edgecolor=SURFACE,
               linewidth=1.2, label="FDE", zorder=4)
    ax.set_yticks(y, run_labels(ordered))
    ax.invert_yaxis()
    ax.set_xlabel("Error (m)")
    add_title(ax, "Endpoint error vs average error",
              "each line connects the ADE and FDE of one run")
    ax.legend(loc="upper right", frameon=False, handletextpad=0.4,
              borderaxespad=0.2)
    style_axes(ax, grid_axis="x")
    save(fig, out_dir, "fig04_fde_dumbbell")


def fig_observed_stack(runs: list[dict], out_dir: Path) -> None:
    labels = run_labels(runs)
    observed = np.asarray([run["observed_frames"] for run in runs], dtype=float)
    total = np.asarray([run["track_length"] for run in runs], dtype=float)
    coasted = total - observed
    y = np.arange(len(runs))

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.barh(y, observed, height=0.58, color=BLUE, edgecolor=SURFACE,
            linewidth=1.4, label="LiDAR-observed", zorder=3)
    ax.barh(y, coasted, left=observed, height=0.58, color=BLUE_LIGHT,
            edgecolor=SURFACE, linewidth=1.4, label="Coasted (no cluster)",
            zorder=3)
    for yi, obs, coast in zip(y, observed, coasted):
        ax.text(obs / 2.0, yi, f"{int(obs)}", va="center", ha="center",
                fontsize=8.2, color=SURFACE)
        ax.text(obs + coast / 2.0, yi, f"{int(coast)}", va="center",
                ha="center", fontsize=8.2, color=INK2)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, float(np.max(total)) * 1.03)
    ax.set_xlabel("Frames (track length = 498)")
    add_title(ax, "Observed vs coasted frames",
              "coasted frames are JPDA predictions with observed=false")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2,
              frameon=False, handlelength=1.0, columnspacing=1.2)
    style_axes(ax, grid_axis="x")
    save(fig, out_dir, "fig07_observed_stack")


def fig_2d_lollipop(runs: list[dict], out_dir: Path) -> None:
    order = np.argsort([run["image_center_mean_px"] for run in runs])
    ordered = [runs[index] for index in order]
    values = np.asarray([run["image_center_mean_px"] for run in ordered],
                        dtype=float)
    y = np.arange(len(ordered))
    mean = float(np.mean(values))

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.hlines(y, 0, values, color=BLUE_MID, linewidth=1.4, zorder=2)
    ax.scatter(values, y, s=34, color=BLUE, edgecolor=SURFACE,
               linewidth=1.2, zorder=4)
    ax.axvline(mean, color=INK2, linewidth=0.9, zorder=1)
    ax.text(mean, -0.9, f"mean {mean:.2f} px", ha="center", va="bottom",
            fontsize=8.5, color=INK2)
    ax.set_yticks(y, run_labels(ordered))
    ax.invert_yaxis()
    ax.set_xlim(0, float(np.max(values)) * 1.15)
    ax.set_xlabel("2D box center error (px)")
    add_title(ax, "2D box center error per run",
              "LiDAR-cluster projection vs truth-center projection")
    style_axes(ax, grid_axis="x")
    save(fig, out_dir, "fig08_2d_lollipop")


def load_replay_series(path: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    times_by_seed: dict[int, list[float]] = {}
    values_by_seed: dict[int, list[float]] = {}
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            seed = int(row["Seed"])
            times_by_seed.setdefault(seed, []).append(float(row["Timestamp"]))
            values_by_seed.setdefault(seed, []).append(
                float(row["ErrTrack_m"]) * 1000.0)
    return {
        seed: (np.asarray(times_by_seed[seed], dtype=float),
               np.asarray(values_by_seed[seed], dtype=float))
        for seed in sorted(times_by_seed)
    }


def fig_replay_ecdf(series: dict[int, tuple[np.ndarray, np.ndarray]],
                    out_dir: Path) -> None:
    seeds = sorted(series)
    if not seeds:
        print("[figures] 没有找到 replay_errors.csv，跳过复现误差图")
        return
    all_values = np.concatenate([series[seed][1] for seed in seeds])

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for seed in seeds:
        values = np.sort(series[seed][1])
        fraction = np.arange(1, values.size + 1) / values.size
        ax.plot(values, fraction, color=BLUE_LIGHT, linewidth=1.0,
                alpha=0.9, zorder=2)
    pooled = np.sort(all_values)
    fraction = np.arange(1, pooled.size + 1) / pooled.size
    ax.plot(pooled, fraction, color=BLUE, linewidth=2.0,
            label=f"All {pooled.size:,} steps", zorder=3)
    ax.plot([], [], color=BLUE_LIGHT, linewidth=1.2, label="Individual run")

    median = float(np.median(all_values))
    p95 = float(np.percentile(all_values, 95))
    ax.axhline(0.95, color=AXIS, linewidth=0.9, zorder=1)
    annotations = (
        (median, 0.5, f"median {median:.2f} mm", (8, 0), "left", "center"),
        (p95, 0.95, f"p95 {p95:.1f} mm", (-8, 8), "right", "bottom"),
    )
    for value, level, label, offset, align, valign in annotations:
        ax.scatter(value, level, s=24, color=BLUE, edgecolor=SURFACE,
                   linewidth=1.0, zorder=4)
        ax.annotate(label, (value, level), xytext=offset,
                    textcoords="offset points", ha=align, va=valign,
                    fontsize=8.2, color=INK2)

    ax.set_xlim(0.0, float(np.max(all_values)) * 1.05)
    ax.set_ylim(0.0, 1.02)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 0.95, 1.0])
    ax.set_xlabel("Replay track error (mm)")
    ax.set_ylabel("Cumulative fraction of steps")
    add_title(ax, "Replay error distribution",
              "empirical CDF; light lines = individual runs")
    ax.legend(loc="lower right", frameon=False, handlelength=1.2,
              borderaxespad=0.3)
    style_axes(ax)
    save(fig, out_dir, "fig09_replay_ecdf")


# ---------------------------------------------------------------------------
# 总组图：流程图 + 六张面板
# ---------------------------------------------------------------------------
def compose_figure(panel_dir: Path, flow_path: Path, out_path: Path) -> None:
    ink = "#191919"
    surface = "#ffffff"
    panels = [
        ("b", "fig01_ade_strip.png"),
        ("c", "fig03_max_box.png"),
        ("d", "fig04_fde_dumbbell.png"),
        ("e", "fig07_observed_stack.png"),
        ("f", "fig08_2d_lollipop.png"),
        ("g", "fig09_replay_ecdf.png"),
    ]
    flow = np.asarray(Image.open(flow_path).convert("RGB"))
    images = [
        (letter, np.asarray(Image.open(panel_dir / name).convert("RGB")))
        for letter, name in panels
    ]
    fig = plt.figure(figsize=(5.16, 7.20))
    grid = fig.add_gridspec(
        4, 2, left=0.02, right=0.99, bottom=0.02, top=0.97,
        hspace=0.18, wspace=0.10,
        height_ratios=[1.50, 1.62, 1.62, 1.62],
    )
    flow_ax = fig.add_subplot(grid[0, :])
    flow_ax.imshow(flow)
    flow_ax.set_anchor("N")
    flow_ax.set_xticks([])
    flow_ax.set_yticks([])
    for spine in flow_ax.spines.values():
        spine.set_visible(False)
    flow_ax.set_title("(a)", loc="left", fontsize=7.4, color=ink,
                      fontweight="semibold", pad=2)

    positions = [(1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1)]
    for (letter, image), (row, col) in zip(images, positions):
        ax = fig.add_subplot(grid[row, col])
        ax.imshow(image)
        ax.set_anchor("N")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"({letter})", loc="left", fontsize=7.4, color=ink,
                     fontweight="semibold", pad=2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=surface)
    fig.savefig(out_path.with_suffix(".png"), dpi=300, facecolor=surface)
    plt.close(fig)


def main() -> int:
    runs = load_runs(DATA_DIR / "uav_metrics_summary.csv")
    series = load_replay_series(DATA_DIR / "replay_errors.csv")
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    fig_ade_strip(runs, PANEL_DIR)
    fig_max_box(runs, PANEL_DIR)
    fig_fde_dumbbell(runs, PANEL_DIR)
    fig_observed_stack(runs, PANEL_DIR)
    fig_2d_lollipop(runs, PANEL_DIR)
    fig_replay_ecdf(series, PANEL_DIR)
    compose_figure(PANEL_DIR, ASSET_DIR / "flow_diagram.png",
                   OUT_DIR / "fig_all_uav.pdf")
    print(f"[uav] saved panels + fig_all_uav to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
