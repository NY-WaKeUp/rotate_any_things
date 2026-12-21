#!/usr/bin/env python3
"""Publication-grade RL learning-curve generator for TensorBoard runs.

Implements four academic visual presets:
1. ``levine-signature``: RAIL/BAIR (Sergey Levine & Abigail O'Neill) inspired open-axis
   style with outward-offset spines, contoured uncertainty bands (fill + edge contour),
   faint individual seed hairlines, and non-overlapping endpoint value callouts.
2. ``bair-classic``: Classic BAIR/SAC/CQL/IQL soft cool-gray canvas (#F2F4F8) with crisp
   white gridlines and Seaborn-Deep palette.
3. ``openx-rliable``: Open X-Embodiment / RLPD / rliable style using Interquartile Mean
   (IQM) or Mean with bootstrap CI / SD, top-outside horizontal legend bar, and task
   milestone reference lines.
4. ``ieee-tro``: IEEE TRO / Science Robotics 4-sided boxed frame with inward ticks and
   Okabe-Ito colorblind-safe palette.
"""

from __future__ import annotations

import argparse
import csv
import glob
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

matplotlib.use("Agg")


@dataclass(frozen=True)
class StylePreset:
    """Visual configuration for a publication curve style."""

    name: str
    title_label: str
    panel_facecolor: str
    figure_facecolor: str
    grid_color: str
    grid_linestyle: str
    grid_linewidth: float
    grid_alpha: float
    spine_color: str
    spine_linewidth: float
    top_right_spines: bool
    left_bottom_spines: bool
    spine_offset_pt: float
    tick_direction: str
    band_alpha: float
    band_contour_lw: float
    band_contour_alpha: float
    show_seed_hairlines: bool
    seed_hairline_lw: float
    seed_hairline_alpha: float
    show_endpoint_callout: bool
    mean_linewidth: float
    palette: tuple[str, ...]
    font_family: str = "sans-serif"
    legend_position: str = "top"
    ours_markers: bool = False
    minor_grid: bool = False


PRESETS: dict[str, StylePreset] = {
    "levine-signature": StylePreset(
        name="levine-signature",
        title_label="Style A: RAIL/Levine Signature (Offset Spines + Contoured Band + Seed Hairlines)",
        panel_facecolor="#FFFFFF",
        figure_facecolor="#FFFFFF",
        grid_color="#E2E7F0",
        grid_linestyle="--",
        grid_linewidth=0.65,
        grid_alpha=0.85,
        spine_color="#2B2D42",
        spine_linewidth=0.95,
        top_right_spines=False,
        left_bottom_spines=True,
        spine_offset_pt=4.0,
        tick_direction="out",
        band_alpha=0.15,
        band_contour_lw=0.65,
        band_contour_alpha=0.42,
        show_seed_hairlines=True,
        seed_hairline_lw=0.65,
        seed_hairline_alpha=0.25,
        show_endpoint_callout=True,
        mean_linewidth=2.35,
        palette=("#D1495B", "#2B59C3", "#2A9D8F", "#E07A5F", "#5C677D"),
    ),
    "bair-classic": StylePreset(
        name="bair-classic",
        title_label="Style B: Classic BAIR / Pieter Abbeel & Levine (Soft Gray Canvas + White Grid)",
        panel_facecolor="#F2F4F8",
        figure_facecolor="#FFFFFF",
        grid_color="#FFFFFF",
        grid_linestyle="-",
        grid_linewidth=1.15,
        grid_alpha=1.0,
        spine_color="#D0D5DD",
        spine_linewidth=0.75,
        top_right_spines=False,
        left_bottom_spines=False,
        spine_offset_pt=0.0,
        tick_direction="out",
        band_alpha=0.22,
        band_contour_lw=0.0,
        band_contour_alpha=0.0,
        show_seed_hairlines=False,
        seed_hairline_lw=0.0,
        seed_hairline_alpha=0.0,
        show_endpoint_callout=False,
        mean_linewidth=2.20,
        palette=("#C44E52", "#4C72B0", "#55A868", "#DD8452", "#8172B3"),
    ),
    "openx-rliable": StylePreset(
        name="openx-rliable",
        title_label="Style C: BAIR / RLPD & rliable (IQM + Clean Despine + Milestones)",
        panel_facecolor="#FFFFFF",
        figure_facecolor="#FFFFFF",
        grid_color="#EAECEF",
        grid_linestyle="-",
        grid_linewidth=0.70,
        grid_alpha=0.90,
        spine_color="#343A40",
        spine_linewidth=0.90,
        top_right_spines=False,
        left_bottom_spines=True,
        spine_offset_pt=0.0,
        tick_direction="out",
        band_alpha=0.20,
        band_contour_lw=0.45,
        band_contour_alpha=0.30,
        show_seed_hairlines=False,
        seed_hairline_lw=0.0,
        seed_hairline_alpha=0.0,
        show_endpoint_callout=True,
        mean_linewidth=2.30,
        palette=("#E63946", "#1D3557", "#2A9D8F", "#F4A261", "#6C757D"),
    ),
    "ieee-tro": StylePreset(
        name="ieee-tro",
        title_label="Style D: IEEE TRO / Science Robotics (4-Sided Boxed Frame + Inward Ticks + Okabe-Ito)",
        panel_facecolor="#FFFFFF",
        figure_facecolor="#FFFFFF",
        grid_color="#E5E9F0",
        grid_linestyle=":",
        grid_linewidth=0.70,
        grid_alpha=0.90,
        spine_color="#1E293B",
        spine_linewidth=0.90,
        top_right_spines=True,
        left_bottom_spines=True,
        spine_offset_pt=0.0,
        tick_direction="in",
        band_alpha=0.16,
        band_contour_lw=0.55,
        band_contour_alpha=0.35,
        show_seed_hairlines=True,
        seed_hairline_lw=0.55,
        seed_hairline_alpha=0.20,
        show_endpoint_callout=False,
        mean_linewidth=2.15,
        palette=("#D55E00", "#0072B2", "#009E73", "#CC79A7", "#7F7F7F"),
    ),
    "simlauncher": StylePreset(
        name="simlauncher",
        title_label="Style E: SimLauncher Exact (4-Sided Box + Solid Grid + Times Serif + Blue/Purple + Bottom Legend)",
        panel_facecolor="#FFFFFF",
        figure_facecolor="#FFFFFF",
        grid_color="#D5D9E2",
        grid_linestyle="-",
        grid_linewidth=0.65,
        grid_alpha=0.85,
        spine_color="#111111",
        spine_linewidth=0.85,
        top_right_spines=True,
        left_bottom_spines=True,
        spine_offset_pt=0.0,
        tick_direction="out",
        band_alpha=0.18,
        band_contour_lw=0.0,
        band_contour_alpha=0.0,
        show_seed_hairlines=False,
        seed_hairline_lw=0.0,
        seed_hairline_alpha=0.0,
        show_endpoint_callout=False,
        mean_linewidth=2.05,
        palette=("#1F77B4", "#7E57C2", "#4BA3C3", "#C06C84", "#7F8C8D"),
        font_family="serif",
        legend_position="bottom",
    ),
    "abbeel-simlauncher-plus": StylePreset(
        name="abbeel-simlauncher-plus",
        title_label="Style F: SimLauncher × Abbeel/Levine Signature (Serif + Boxed Solid Grid + Contoured Band + Seed Traces)",
        panel_facecolor="#FFFFFF",
        figure_facecolor="#FFFFFF",
        grid_color="#DCE1E9",
        grid_linestyle="-",
        grid_linewidth=0.65,
        grid_alpha=0.85,
        spine_color="#1E293B",
        spine_linewidth=0.90,
        top_right_spines=True,
        left_bottom_spines=True,
        spine_offset_pt=0.0,
        tick_direction="out",
        band_alpha=0.15,
        band_contour_lw=0.60,
        band_contour_alpha=0.40,
        show_seed_hairlines=True,
        seed_hairline_lw=0.60,
        seed_hairline_alpha=0.22,
        show_endpoint_callout=True,
        mean_linewidth=2.25,
        palette=("#1D63B8", "#7E42B3", "#2A9D8F", "#D95F43", "#64748B"),
        font_family="serif",
        legend_position="bottom",
    ),
    "e1-nordic": StylePreset(
        name="e1-nordic",
        title_label="Style E1: Nordic Indigo-Teal-Plum (SimLauncher Vibe + Silk 0.4pt Band Edge + Charcoal Box)",
        panel_facecolor="#FAFBFC",
        figure_facecolor="#FFFFFF",
        grid_color="#DFE4EC",
        grid_linestyle="-",
        grid_linewidth=0.65,
        grid_alpha=0.90,
        spine_color="#2C3E50",
        spine_linewidth=0.85,
        top_right_spines=True,
        left_bottom_spines=True,
        spine_offset_pt=0.0,
        tick_direction="out",
        band_alpha=0.16,
        band_contour_lw=0.42,
        band_contour_alpha=0.30,
        show_seed_hairlines=False,
        seed_hairline_lw=0.0,
        seed_hairline_alpha=0.0,
        show_endpoint_callout=False,
        mean_linewidth=2.15,
        palette=("#1B4F9C", "#168AAD", "#7B52AB", "#B85D6F", "#64748B"),
        font_family="serif",
        legend_position="bottom",
    ),
    "e2-glacial-markers": StylePreset(
        name="e2-glacial-markers",
        title_label="Style E2: Glacial Cobalt-Sage-Violet (SimLauncher Vibe + Periodic 'Ours' Markers + Major/Minor Grid)",
        panel_facecolor="#FFFFFF",
        figure_facecolor="#FFFFFF",
        grid_color="#DCE1E9",
        grid_linestyle="-",
        grid_linewidth=0.65,
        grid_alpha=0.90,
        spine_color="#1E293B",
        spine_linewidth=0.85,
        top_right_spines=True,
        left_bottom_spines=True,
        spine_offset_pt=0.0,
        tick_direction="out",
        band_alpha=0.17,
        band_contour_lw=0.38,
        band_contour_alpha=0.28,
        show_seed_hairlines=False,
        seed_hairline_lw=0.0,
        seed_hairline_alpha=0.0,
        show_endpoint_callout=False,
        mean_linewidth=2.15,
        palette=("#1D4ED8", "#6D59A3", "#2A9D8F", "#C46858", "#64748B"),
        font_family="serif",
        legend_position="bottom",
        ours_markers=True,
        minor_grid=True,
    ),
    "e3-sapphire-softbox": StylePreset(
        name="e3-sapphire-softbox",
        title_label="Style E3: Cool-Ice Sapphire-Mauve-Cyan (SimLauncher Vibe + Soft Ice Panel #F7F9FC + Inward Ticks)",
        panel_facecolor="#F7F9FC",
        figure_facecolor="#FFFFFF",
        grid_color="#E1E6EF",
        grid_linestyle="-",
        grid_linewidth=0.70,
        grid_alpha=0.95,
        spine_color="#334155",
        spine_linewidth=0.85,
        top_right_spines=True,
        left_bottom_spines=True,
        spine_offset_pt=0.0,
        tick_direction="in",
        band_alpha=0.18,
        band_contour_lw=0.40,
        band_contour_alpha=0.28,
        show_seed_hairlines=False,
        seed_hairline_lw=0.0,
        seed_hairline_alpha=0.0,
        show_endpoint_callout=False,
        mean_linewidth=2.15,
        palette=("#0F52BA", "#8856A7", "#3895B2", "#BC656D", "#64748B"),
        font_family="serif",
        legend_position="bottom",
    ),
}


@dataclass(frozen=True)
class MetricSpec:
    """Configuration for a plotted scalar tag."""

    tag: str
    stem: str
    ylabel: str
    title: str
    clip_01: bool = False
    milestone_y: float | None = None
    milestone_label: str | None = None


DEFAULT_METRICS: tuple[MetricSpec, ...] = (
    MetricSpec(
        tag="rewards/iter",
        stem="episode_return",
        ylabel="Episode Return",
        title="Training Return",
        clip_01=False,
    ),
    MetricSpec(
        tag="Episode/Metrics/phases_completed",
        stem="phases_completed",
        ylabel="Completed Phases (π rad / phase)",
        title="Completed Phases per Episode",
        clip_01=False,
        milestone_y=4.0,
        milestone_label="2 Full Turns (4π)",
    ),
    MetricSpec(
        tag="Episode/Metrics/fall_any",
        stem="fall_rate",
        ylabel="Drop / Out-of-Bounds Rate",
        title="Object Drop Rate (Lower is Better)",
        clip_01=True,
    ),
    MetricSpec(
        tag="Episode/Metrics/center_drift",
        stem="center_drift",
        ylabel="Palm Center Drift (m)",
        title="Ball-Pair Midpoint Drift",
        clip_01=False,
        milestone_y=0.021,
        milestone_label="Gate Limit (2.1 cm)",
    ),
)


def trailing_rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Causal trailing moving average of a 1-D array."""
    n: int = int(values.shape[0])
    out: np.ndarray = np.empty(n, dtype=np.float64)
    csum: np.ndarray = np.cumsum(np.insert(values.astype(np.float64), 0, 0.0))
    for i in range(n):
        lo: int = max(0, i - window + 1)
        out[i] = (csum[i + 1] - csum[lo]) / float(i - lo + 1)
    return out


def compute_iqm(matrix: np.ndarray) -> np.ndarray:
    """Interquartile mean across axis=0 (seeds) for each time step."""
    n_seeds: int = int(matrix.shape[0])
    if n_seeds < 4:
        return np.mean(matrix, axis=0)
    sorted_m: np.ndarray = np.sort(matrix, axis=0)
    lo: int = max(1, n_seeds // 4)
    hi: int = min(n_seeds - 1, n_seeds - lo)
    return np.mean(sorted_m[lo:hi], axis=0)


def load_run_scalars(
    run_dir: Path,
    tags: Sequence[str],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load (steps, values) arrays for requested tags from a run directory."""
    pattern: str = str(run_dir / "**" / "events.out.tfevents.*")
    ev_files: list[str] = sorted(glob.glob(pattern, recursive=True))
    if not ev_files:
        raise FileNotFoundError(f"No event file found under {run_dir}")
    ea: EventAccumulator = EventAccumulator(ev_files[-1], size_guidance={"scalars": 0})
    ea.Reload()
    avail: set[str] = set(ea.Tags().get("scalars", []))
    result: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for t in tags:
        if t not in avail:
            continue
        events = ea.Scalars(t)
        if not events:
            continue
        steps: np.ndarray = np.array([int(e.step) for e in events], dtype=np.int64)
        vals: np.ndarray = np.array([float(e.value) for e in events], dtype=np.float64)
        order: np.ndarray = np.argsort(steps, kind="stable")
        steps = steps[order]
        vals = vals[order]
        unique_steps: np.ndarray
        unique_idx: np.ndarray
        unique_steps, unique_idx = np.unique(steps, return_index=True)
        result[t] = (unique_steps, vals[unique_idx])
    return result


def apply_preset_axes(ax: Axes, preset: StylePreset) -> None:
    """Configure spine, background, tick, and grid styling on a Matplotlib Axes."""
    ax.set_facecolor(preset.panel_facecolor)
    ax.set_axisbelow(True)
    ax.grid(
        True,
        which="major",
        linestyle=preset.grid_linestyle,
        linewidth=preset.grid_linewidth,
        color=preset.grid_color,
        alpha=preset.grid_alpha,
    )
    if preset.minor_grid:
        ax.minorticks_on()
        ax.grid(
            True,
            which="minor",
            linestyle="-",
            linewidth=0.35,
            color="#EEF1F6",
            alpha=0.80,
        )
        ax.tick_params(axis="both", which="minor", length=0.0)
    for side in ("top", "right"):
        spine = ax.spines[side]
        spine.set_visible(preset.top_right_spines)
        if preset.top_right_spines:
            spine.set_color(preset.spine_color)
            spine.set_linewidth(preset.spine_linewidth)
    for side in ("left", "bottom"):
        spine = ax.spines[side]
        spine.set_visible(preset.left_bottom_spines)
        if preset.left_bottom_spines:
            spine.set_color(preset.spine_color)
            spine.set_linewidth(preset.spine_linewidth)
            if preset.spine_offset_pt > 0.0:
                spine.set_position(("outward", preset.spine_offset_pt))
    ax.tick_params(
        axis="both",
        which="major",
        direction=preset.tick_direction,
        labelsize=9,
        colors="#2B2D42",
        length=3.5 if preset.left_bottom_spines else 0.0,
        width=0.85,
        top=preset.top_right_spines and preset.tick_direction == "in",
        right=preset.top_right_spines and preset.tick_direction == "in",
    )


def plot_metric_on_ax(
    ax: Axes,
    metric: MetricSpec,
    preset: StylePreset,
    exp_series: list[tuple[str, np.ndarray, list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]],
    frames_per_iter: int,
    agg_mode: str,
) -> None:
    """Render one metric across one or more experimental conditions onto ax."""
    apply_preset_axes(ax, preset)
    callouts: list[tuple[float, float, str, str, int]] = []

    for idx, (exp_label, common_steps, seed_arrays, raw_hairlines) in enumerate(exp_series):
        color: str = preset.palette[idx % len(preset.palette)]
        x_millions: np.ndarray = (common_steps.astype(np.float64) * float(frames_per_iter)) / 1e6
        mat: np.ndarray = np.vstack(seed_arrays)  # [n_seeds, T], complete on common_steps
        n_seeds: int = int(mat.shape[0])

        if preset.show_seed_hairlines:
            for hx_steps, hy_vals in raw_hairlines:
                hx_m: np.ndarray = (hx_steps.astype(np.float64) * float(frames_per_iter)) / 1e6
                ax.plot(
                    hx_m,
                    hy_vals,
                    color=color,
                    linewidth=preset.seed_hairline_lw,
                    alpha=preset.seed_hairline_alpha,
                    linestyle="-",
                    zorder=2 + idx,
                )

        center: np.ndarray
        if agg_mode == "iqm":
            center = compute_iqm(mat)
        else:
            center = np.mean(mat, axis=0)

        std: np.ndarray = (
            np.std(mat, axis=0, ddof=1) if n_seeds > 1 else np.zeros_like(center)
        )
        lower: np.ndarray
        upper: np.ndarray
        if agg_mode == "mean_min_max":
            lower = np.min(mat, axis=0)
            upper = np.max(mat, axis=0)
        else:
            lower = center - std
            upper = center + std

        disp_lower: np.ndarray = np.clip(lower, 0.0, 1.0) if metric.clip_01 else lower
        disp_upper: np.ndarray = np.clip(upper, 0.0, 1.0) if metric.clip_01 else upper

        ax.fill_between(
            x_millions,
            disp_lower,
            disp_upper,
            color=color,
            alpha=preset.band_alpha,
            linewidth=0.0,
            zorder=3 + idx,
        )
        if preset.band_contour_lw > 0.0 and n_seeds > 1:
            ax.plot(
                x_millions,
                disp_lower,
                color=color,
                linewidth=preset.band_contour_lw,
                alpha=preset.band_contour_alpha,
                zorder=3 + idx,
            )
            ax.plot(
                x_millions,
                disp_upper,
                color=color,
                linewidth=preset.band_contour_lw,
                alpha=preset.band_contour_alpha,
                zorder=3 + idx,
            )

        marker_step: int = max(1, int(x_millions.size // 9))
        use_marker: str | None = "o" if (preset.ours_markers and idx == 0) else None
        ax.plot(
            x_millions,
            center,
            color=color,
            linewidth=preset.mean_linewidth if idx == 0 else max(1.75, preset.mean_linewidth - 0.35),
            marker=use_marker,
            markevery=marker_step if use_marker else None,
            markersize=4.0 if use_marker else 0.0,
            markerfacecolor=color,
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.65,
            label=f"{exp_label} (n={n_seeds})",
            zorder=5 + (len(exp_series) - idx),
        )

        if preset.show_endpoint_callout and x_millions.size > 0:
            end_x: float = float(x_millions[-1])
            end_y: float = float(center[-1])
            ax.scatter(
                [end_x],
                [end_y],
                color=color,
                s=22,
                zorder=8 + idx,
                edgecolors="#FFFFFF",
                linewidths=0.7,
            )
            fmt_str: str = (
                f"{end_y:.3f}"
                if abs(end_y) < 0.1
                else (f"{end_y:.2f}" if abs(end_y) < 20.0 else f"{end_y:.0f}")
            )
            callouts.append((end_y, end_x, fmt_str, color, idx))

    if metric.clip_01:
        ax.set_ylim(-0.02, 1.03)
    ax.margins(x=0.08)

    if metric.milestone_y is not None:
        ax.axhline(
            metric.milestone_y,
            color="#64748B",
            linestyle=":",
            linewidth=0.95,
            alpha=0.85,
            zorder=4,
        )
        if metric.milestone_label:
            xlim: tuple[float, float] = ax.get_xlim()
            ax.text(
                xlim[0] + 0.025 * (xlim[1] - xlim[0]),
                metric.milestone_y,
                metric.milestone_label,
                fontsize=7.5,
                fontweight="medium",
                color="#475569",
                va="center",
                ha="left",
                zorder=9,
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": preset.panel_facecolor,
                    "edgecolor": "none",
                    "alpha": 0.88,
                },
            )

    # Resolve vertical label collisions for endpoint callouts
    if callouts:
        ylim: tuple[float, float] = ax.get_ylim()
        y_span: float = max(1e-6, ylim[1] - ylim[0])
        min_gap: float = 0.065 * y_span
        sorted_c: list[tuple[float, float, str, str, int]] = sorted(callouts, key=lambda c: c[0])
        adjusted_y: list[float] = [c[0] for c in sorted_c]
        for i in range(1, len(adjusted_y)):
            if adjusted_y[i] - adjusted_y[i - 1] < min_gap:
                adjusted_y[i] = adjusted_y[i - 1] + min_gap
        for (orig_y, end_x, fmt_str, color, z_idx), disp_y in zip(sorted_c, adjusted_y):
            ax.annotate(
                fmt_str,
                xy=(end_x, orig_y),
                xytext=(end_x + 0.015 * (ax.get_xlim()[1] - ax.get_xlim()[0]), disp_y),
                textcoords="data",
                fontsize=8,
                fontweight="bold",
                color=color,
                va="center",
                ha="left",
                zorder=9 + z_idx,
            )

    for label_t in (*ax.get_xticklabels(), *ax.get_yticklabels()):
        label_t.set_fontfamily(preset.font_family)
    ax.set_title(
        metric.title,
        fontsize=10.8,
        fontweight="bold",
        fontfamily=preset.font_family,
        color="#111827",
        pad=7,
    )
    ax.set_xlabel(
        "Environment Frames (Millions)",
        fontsize=9.5,
        fontfamily=preset.font_family,
        color="#1F2937",
    )
    ax.set_ylabel(
        metric.ylabel,
        fontsize=9.5,
        fontfamily=preset.font_family,
        color="#1F2937",
    )


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="Plot RL research curves.")
    parser.add_argument(
        "--exp",
        action="append",
        required=True,
        help="Experiment specification: 'Label=run_dir1,run_dir2,...'",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for figures and CSVs.",
    )
    parser.add_argument(
        "--style",
        type=str,
        default="e1-nordic",
        choices=("all", *PRESETS.keys()),
        help="Visual preset name (default: 'e1-nordic') or 'all' to generate all style sheets.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=25,
        help="Trailing rolling-mean smoothing window (in logged iterations).",
    )
    parser.add_argument(
        "--frames-per-iter",
        type=int,
        default=8192,
        help="Environment steps/frames per logged PPO iteration (1024 envs * 8 horizon = 8192).",
    )
    parser.add_argument(
        "--agg",
        type=str,
        default="mean_std",
        choices=("mean_std", "iqm", "mean_min_max"),
        help="Cross-seed aggregation estimator.",
    )
    parser.add_argument(
        "--horizon",
        type=str,
        default="shortest",
        choices=("shortest", "full"),
        help="Step alignment horizon across seeds.",
    )
    args: argparse.Namespace = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tags: list[str] = [m.tag for m in DEFAULT_METRICS]
    parsed_exps: list[tuple[str, list[Path]]] = []
    for raw_spec in args.exp:
        label: str
        paths_str: str
        label, paths_str = raw_spec.split("=", 1)
        run_paths: list[Path] = [Path(p.strip()) for p in paths_str.split(",") if p.strip()]
        parsed_exps.append((label.strip(), run_paths))

    raw_rows: list[dict[str, object]] = []
    smoothed_rows: list[dict[str, object]] = []
    agg_rows: list[dict[str, object]] = []

    metric_exp_data: dict[
        str,
        list[tuple[str, np.ndarray, list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]],
    ] = {m.tag: [] for m in DEFAULT_METRICS}

    for exp_label, run_paths in parsed_exps:
        loaded_runs: list[tuple[str, dict[str, tuple[np.ndarray, np.ndarray]]]] = []
        for rp in run_paths:
            run_name: str = rp.name
            scalars: dict[str, tuple[np.ndarray, np.ndarray]] = load_run_scalars(rp, tags)
            loaded_runs.append((run_name, scalars))

        for m in DEFAULT_METRICS:
            valid_runs: list[tuple[str, np.ndarray, np.ndarray]] = []
            for r_name, sc in loaded_runs:
                if m.tag in sc:
                    st: np.ndarray
                    vl: np.ndarray
                    st, vl = sc[m.tag]
                    valid_runs.append((r_name, st, vl))
            if not valid_runs:
                continue

            # Shortest common horizon across all seeds in this experiment prevents sample-size
            # drop jumps at the end of the curve; full horizon plots individual seed hairlines
            # up to their full length while keeping the aggregate mean on the common horizon
            # (or extending runs that finished >=95% of max_step via terminal value hold).
            max_end: int = max(int(st[-1]) for _, st, _ in valid_runs)
            min_end: int = min(int(st[-1]) for _, st, _ in valid_runs)
            horizon_end: int = (
                max_end
                if (args.horizon == "full" and min_end >= int(0.95 * max_end))
                else min_end
            )
            min_first_step: int = max(int(st[0]) for _, st, _ in valid_runs)
            common_steps: np.ndarray = np.arange(min_first_step, horizon_end + 1, dtype=np.int64)
            seed_smoothed_list: list[np.ndarray] = []
            raw_hairlines: list[tuple[np.ndarray, np.ndarray]] = []

            for seed_idx, (r_name, st, vl) in enumerate(valid_runs):
                sm_full: np.ndarray = trailing_rolling_mean(vl, int(args.window))
                raw_hairlines.append((st, sm_full))
                interp_raw: np.ndarray = np.interp(common_steps, st, vl)
                interp_sm: np.ndarray = np.interp(common_steps, st, sm_full)
                seed_smoothed_list.append(interp_sm)

                for step_val, r_v, s_v in zip(common_steps[::10], interp_raw[::10], interp_sm[::10]):
                    raw_rows.append(
                        {
                            "experiment": exp_label,
                            "run": r_name,
                            "seed_index": seed_idx,
                            "step": int(step_val),
                            "frames": int(step_val) * int(args.frames_per_iter),
                            "metric": m.stem,
                            "value": float(r_v),
                        }
                    )
                    smoothed_rows.append(
                        {
                            "experiment": exp_label,
                            "run": r_name,
                            "seed_index": seed_idx,
                            "step": int(step_val),
                            "frames": int(step_val) * int(args.frames_per_iter),
                            "metric": m.stem,
                            "window": int(args.window),
                            "value": float(s_v),
                        }
                    )

            metric_exp_data[m.tag].append(
                (exp_label, common_steps, seed_smoothed_list, raw_hairlines)
            )

            mat: np.ndarray = np.vstack(seed_smoothed_list)
            n_seeds: int = int(mat.shape[0])
            mean_arr: np.ndarray = np.mean(mat, axis=0)
            std_arr: np.ndarray = (
                np.std(mat, axis=0, ddof=1) if n_seeds > 1 else np.zeros_like(mean_arr)
            )
            min_arr: np.ndarray = np.min(mat, axis=0)
            max_arr: np.ndarray = np.max(mat, axis=0)
            for idx_s in range(0, common_steps.size, 10):
                st_i: int = int(common_steps[idx_s])
                agg_rows.append(
                    {
                        "experiment": exp_label,
                        "metric": m.stem,
                        "step": st_i,
                        "frames": st_i * int(args.frames_per_iter),
                        "mean": float(mean_arr[idx_s]),
                        "std": float(std_arr[idx_s]),
                        "min": float(min_arr[idx_s]),
                        "max": float(max_arr[idx_s]),
                        "lower": float(mean_arr[idx_s] - std_arr[idx_s]),
                        "upper": float(mean_arr[idx_s] + std_arr[idx_s]),
                        "aggregation_mode": str(args.agg),
                        "seed_count": n_seeds,
                    }
                )

    for csv_name, rows in (
        ("raw.csv", raw_rows),
        ("smoothed.csv", smoothed_rows),
        ("aggregate.csv", agg_rows),
    ):
        if not rows:
            continue
        csv_path: Path = out_dir / csv_name
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer: csv.DictWriter = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    selected_styles: list[StylePreset] = (
        list(PRESETS.values()) if args.style == "all" else [PRESETS[args.style]]
    )

    for preset in selected_styles:
        style_dir: Path = out_dir / preset.name
        style_dir.mkdir(parents=True, exist_ok=True)
        effective_agg: str = (
            "iqm" if preset.name == "openx-rliable" and args.agg == "mean_std" else str(args.agg)
        )

        # 1. Generate 2x2 multi-metric paper showcase figure for this style
        fig_grid: Figure
        axes_grid: np.ndarray
        fig_grid, axes_grid = plt.subplots(2, 2, figsize=(9.8, 6.8), dpi=300)
        fig_grid.patch.set_facecolor(preset.figure_facecolor)

        for ax, m in zip(axes_grid.flat, DEFAULT_METRICS):
            plot_metric_on_ax(
                ax=ax,
                metric=m,
                preset=preset,
                exp_series=metric_exp_data[m.tag],
                frames_per_iter=int(args.frames_per_iter),
                agg_mode=effective_agg,
            )

        handles: list[object]
        labels: list[str]
        handles, labels = axes_grid.flat[0].get_legend_handles_labels()
        total_label_chars: int = sum(len(lbl) for lbl in labels)
        legend_ncol: int = (
            2
            if (len(labels) >= 4 or total_label_chars > 95)
            else max(1, len(labels))
        )
        n_legend_rows: int = (len(labels) + legend_ncol - 1) // max(1, legend_ncol)
        if preset.legend_position == "bottom":
            bot_rect: float = 0.085 if n_legend_rows >= 2 else 0.055
            if handles:
                fig_grid.legend(
                    handles,
                    labels,
                    loc="lower center",
                    bbox_to_anchor=(0.5, 0.008),
                    ncol=legend_ncol,
                    frameon=False,
                    prop={"family": preset.font_family, "size": 9.2},
                )
            fig_grid.suptitle(
                preset.title_label,
                fontsize=11.5,
                fontweight="bold",
                fontfamily=preset.font_family,
                color="#0F172A",
                y=0.988,
            )
            fig_grid.tight_layout(rect=(0.0, bot_rect, 1.0, 0.955))
        else:
            top_rect: float = 0.905 if n_legend_rows >= 2 else 0.925
            if handles:
                fig_grid.legend(
                    handles,
                    labels,
                    loc="upper center",
                    bbox_to_anchor=(0.5, 0.965),
                    ncol=legend_ncol,
                    frameon=preset.name != "openx-rliable",
                    facecolor="#FFFFFF",
                    edgecolor="#E2E8F0",
                    fontsize=9.0,
                )
            fig_grid.suptitle(
                preset.title_label,
                fontsize=11.5,
                fontweight="bold",
                fontfamily=preset.font_family,
                color="#0F172A",
                y=0.994,
            )
            fig_grid.tight_layout(rect=(0.0, 0.0, 1.0, top_rect))
        fig_grid.savefig(out_dir / f"showcase_{preset.name}.png", dpi=300)
        fig_grid.savefig(out_dir / f"showcase_{preset.name}.pdf")
        plt.close(fig_grid)

        # 2. Generate standalone single-metric paper figures (no decorative suptitle)
        for m in DEFAULT_METRICS:
            fig_single: Figure
            ax_single: Axes
            fig_single, ax_single = plt.subplots(1, 1, figsize=(4.8, 3.4), dpi=300)
            fig_single.patch.set_facecolor(preset.figure_facecolor)
            plot_metric_on_ax(
                ax=ax_single,
                metric=m,
                preset=preset,
                exp_series=metric_exp_data[m.tag],
                frames_per_iter=int(args.frames_per_iter),
                agg_mode=effective_agg,
            )
            h_s: list[object]
            l_s: list[str]
            h_s, l_s = ax_single.get_legend_handles_labels()
            if len(l_s) >= 2:
                ax_single.legend(
                    h_s,
                    l_s,
                    loc="best",
                    frameon=True,
                    facecolor="#FFFFFF",
                    edgecolor="#E2E8F0",
                    framealpha=0.9,
                    fontsize=8.5,
                )
            fig_single.tight_layout()
            fig_single.savefig(style_dir / f"{m.stem}.png", dpi=300)
            fig_single.savefig(style_dir / f"{m.stem}.pdf")
            plt.close(fig_single)

    print(f"Successfully generated curves in {out_dir}")


if __name__ == "__main__":
    main()
