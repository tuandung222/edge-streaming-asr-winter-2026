"""Shared publication-grade plotting theme for edge-streaming-asr-winter-2026."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

PALETTE: dict[str, str] = {
    "navy": "#0F172A",
    "slate": "#334155",
    "muted": "#64748B",
    "grid": "#E2E8F0",
    "bg": "#F8FAFC",
    "blue": "#2563EB",
    "sky": "#0284C7",
    "teal": "#0D9488",
    "emerald": "#059669",
    "amber": "#D97706",
    "rose": "#E11D48",
    "violet": "#7C3AED",
}


def apply_publication_style() -> None:
    """Apply clean, modern research-blog Matplotlib defaults."""
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 180,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": PALETTE["bg"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": PALETTE["slate"],
            "axes.titlecolor": PALETTE["navy"],
            "axes.titleweight": "bold",
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.2,
            "axes.axisbelow": True,
            "xtick.color": PALETTE["slate"],
            "ytick.color": PALETTE["slate"],
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.75,
            "grid.alpha": 0.9,
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Inter",
                "DejaVu Sans",
                "Arial",
                "Helvetica",
            ],
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
            "legend.framealpha": 0.94,
            "legend.fontsize": 8.0,
        }
    )


def style_axes(
    ax: Axes,
    *,
    title: str = "",
    subtitle: str = "",
    xlabel: str = "",
    ylabel: str = "",
    grid_axis: str = "both",
) -> None:
    """Apply consistent titles, axis labels, subtle gridlines, and spine styling."""
    ax.set_facecolor(PALETTE["bg"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    if title:
        if subtitle:
            ax.set_title(
                f"{title}\n",
                loc="left",
                fontsize=10.6,
                fontweight="bold",
                color=PALETTE["navy"],
                pad=10,
            )
            ax.text(
                0.0,
                1.025,
                subtitle,
                transform=ax.transAxes,
                fontsize=8.0,
                color=PALETTE["muted"],
                ha="left",
                va="bottom",
            )
        else:
            ax.set_title(
                title,
                loc="left",
                fontsize=10.4,
                fontweight="bold",
                color=PALETTE["navy"],
                pad=8,
            )
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9.0, color=PALETTE["slate"], labelpad=5)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.0, color=PALETTE["slate"], labelpad=5)
    if grid_axis == "none":
        ax.grid(False)
    else:
        ax.grid(True, axis=grid_axis, color=PALETTE["grid"], linestyle="--", linewidth=0.75)
        ax.set_axisbelow(True)


def add_badge(
    ax: Axes,
    text: str,
    *,
    x: float = 0.985,
    y: float = 0.92,
    color: str = "#059669",
    bg: str = "#FFFFFF",
    ha: str = "right",
    va: str = "top",
    fontsize: float = 7.7,
) -> None:
    """Draw a rounded callout pill badge in axes-fraction coordinates."""
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=fontsize,
        fontweight="bold",
        color=color,
        bbox={
            "boxstyle": "round,pad=0.38,rounding_size=0.25",
            "facecolor": bg,
            "edgecolor": color,
            "linewidth": 0.95,
            "alpha": 0.95,
        },
        zorder=8,
    )
