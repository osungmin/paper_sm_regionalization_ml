#!/usr/bin/env python3
"""
Final Figure 1

(a) Spatial distribution of 35 eligible Asian grids
(b) Nearest-neighbor distance categories

Input:
    modeling/results_final/data/grid_audit.csv

Outputs:
    modeling/results_final/figures/Fig1_final.png
"""

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cartopy.crs as ccrs
import cartopy.feature as cfeature


# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE = Path(__file__).resolve().parent.parent / "modeling" / "results_final"
DATA = BASE / "data" / "grid_audit.csv"
OUT = BASE / "figures"

OUT.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Editable figure settings (no external style file)
# --------------------------------------------------

# Edit these values to control all text sizes (pt).
FIG_WIDTH = 12.5
FIG_HEIGHT = 5.2
DPI = 600
FONT_FAMILY = "DejaVu Sans"
FONT_SIZE = 12
TITLE_SIZE = 14
AXIS_LABEL_SIZE = 13
TICK_SIZE = 12
LEGEND_SIZE = 12
ANNOTATION_SIZE = 12

MAP_TITLE_X, MAP_TITLE_Y, MAP_TITLE_PAD = 0.0, 1.1, 12
BAR_TITLE_X, BAR_TITLE_Y, BAR_TITLE_PAD = 0.0, 0.98, 12

plt.rcParams.update({
    "font.family": FONT_FAMILY,
    "font.size": FONT_SIZE,
    "axes.titlesize": TITLE_SIZE,
    "axes.labelsize": AXIS_LABEL_SIZE,
    "xtick.labelsize": TICK_SIZE,
    "ytick.labelsize": TICK_SIZE,
    "legend.fontsize": LEGEND_SIZE,
    "savefig.dpi": DPI,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    if not DATA.exists():
        raise FileNotFoundError(
            f"Missing input file: {DATA}"
        )

    df = pd.read_csv(
        DATA,
        dtype={"grid_id": str},
    )

    required = {
        "grid_id",
        "lat",
        "lon",
        "nearest_km",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if len(df) != 35:
        raise ValueError(
            f"Expected 35 grids, found {len(df)}"
        )

    if df["grid_id"].duplicated().any():
        raise ValueError(
            "Duplicate grid IDs detected"
        )

    for col in ("lat", "lon", "nearest_km"):
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    if not np.isfinite(
        df[["lat", "lon", "nearest_km"]].to_numpy()
    ).all():
        raise ValueError(
            "Invalid coordinates or distances"
        )

    distances = df["nearest_km"].to_numpy()

    # --------------------------------------------------
    # Distance categories
    # --------------------------------------------------
    # [0,25), [25,50), [50,75), [75,100], (100,inf)
    #
    # The 100-km threshold is treated as inclusive
    # for the near-neighbor category.

    labels = [
        "0–25",
        "25–50",
        "50–75",
        "75–100",
        ">100",
    ]

    counts = np.array([
        np.sum((distances >= 0) & (distances < 25)),
        np.sum((distances >= 25) & (distances < 50)),
        np.sum((distances >= 50) & (distances < 75)),
        np.sum((distances >= 75) & (distances <= 100)),
        np.sum(distances > 100),
    ], dtype=int)

    if counts.sum() != 35:
        raise ValueError(
            "Distance bin counts do not sum to 35"
        )

    n_within_50 = int(np.sum(distances <= 50))
    n_within_100 = int(np.sum(distances <= 100))
    median_distance = float(np.median(distances))

    distance_table = pd.DataFrame({
        "distance_category_km": labels,
        "n_grids": counts,
        "percentage": counts / len(df) * 100,
    })


    print("\nFIGURE 1 DATA CHECK")
    print("=" * 45)
    print("Total grids:", len(df))
    print(
        "Median nearest-neighbor distance:",
        f"{median_distance:.2f} km",
    )
    print(
        "Nearest neighbor within 50 km:",
        f"{n_within_50}/35",
    )
    print(
        "Nearest neighbor within 100 km:",
        f"{n_within_100}/35",
    )
    print("\nDistance category counts:")
    print(
        distance_table.to_string(index=False)
    )

    # --------------------------------------------------
    # Figure layout
    # --------------------------------------------------

    fig = plt.figure(
        figsize=(FIG_WIDTH, FIG_HEIGHT),
        facecolor="white",
    )

    gs = fig.add_gridspec(
        nrows=1,
        ncols=2,
        width_ratios=[1.2, 1.0],
        left=0.055,
        right=0.97,
        bottom=0.15,
        top=0.90,
        wspace=0.23,
    )

    # --------------------------------------------------
    # Panel (a): Asia map
    # --------------------------------------------------

    ax1 = fig.add_subplot(
        gs[0, 0],
        projection=ccrs.PlateCarree(),
    )

    ax1.set_extent(
        [55, 140, 8, 55],
        crs=ccrs.PlateCarree(),
    )

    ax1.add_feature(
        cfeature.LAND,
        facecolor="#F5F5F3",
        zorder=0,
    )

    ax1.add_feature(
        cfeature.OCEAN,
        facecolor="#E8F0F5",
        zorder=0,
    )

    ax1.add_feature(
        cfeature.BORDERS,
        edgecolor="#A6A6A6",
        linewidth=0.5,
        zorder=1,
    )

    ax1.coastlines(
        resolution="110m",
        color="#777777",
        linewidth=0.65,
        zorder=2,
    )

    # All target grids shown using one color.
    # No arbitrary C01–C09 labels.

    ax1.scatter(
        df["lon"],
        df["lat"],
        s=43,
        marker="o",
        facecolor="#C34B3D",
        edgecolor="white",
        linewidth=0.75,
        alpha=0.95,
        transform=ccrs.PlateCarree(),
        zorder=5,
        label="Grid pixels (n=35)",
    )

    gl = ax1.gridlines(
        draw_labels=True,
        linewidth=0.4,
        color="#888888",
        alpha=0.25,
        linestyle="--",
    )

    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": TICK_SIZE}
    gl.ylabel_style = {"size": TICK_SIZE}

    ax1.set_title(
        "(a) Spatial distribution of grid pixels",
        loc="left",
        x=MAP_TITLE_X,
        y=MAP_TITLE_Y,
        fontweight="bold",
        pad=MAP_TITLE_PAD,
    )

    ax1.legend(
        loc="lower left",
        fontsize=LEGEND_SIZE,
        frameon=True,
        framealpha=0.95,
        edgecolor="#DDDDDD",
    )

    # --------------------------------------------------
    # Panel (b): distance category distribution
    # --------------------------------------------------

    ax2 = fig.add_subplot(gs[0, 1])

    x = np.arange(len(labels))

    # Color groups:
    # <50 km: blue
    # 50–100 km: muted blue
    # >100 km: gray
    #
    # Colors distinguish categories, not model quality.

    colors = [
        "#447C9D",
        "#447C9D",
        "#447C9D",
        "#447C9D",
        "#A5A5A5",
    ]

    bars = ax2.bar(
        x,
        counts,
        width=0.72,
        color=colors,
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )

    # Counts above bars
    for bar, count in zip(bars, counts):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.35,
            str(int(count)),
            ha="center",
            va="bottom",
            fontsize=ANNOTATION_SIZE,
            fontweight="bold",
        )

    # Vertical separators between the 50-km,
    # 100-km, and >100-km groups.
    #
    # These are category boundaries, not
    # continuous distance-axis coordinates.

    ax2.axvline(
        1.5,
        color="k",
        linestyle="--",
        linewidth=1.3,
        alpha=0.75,
    )

    ax2.axvline(
        3.5,
        color="k",
        linestyle="--",
        linewidth=1.3,
        alpha=0.75,
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)

    ax2.set_xlabel(
        "Nearest neighbor distance (km)",
        labelpad=8
    )
    ax2.set_ylabel(
        "Number of grid pixels"
    )

    ax2.set_title(
        "(b) Nearest neighbor distance",
        loc="left",
        x=BAR_TITLE_X,
        y=BAR_TITLE_Y,
        fontweight="bold",
        pad=BAR_TITLE_PAD,
    )

    ax2.set_ylim(
        0,
        max(counts.max() * 1.27, 8),
    )

    ax2.set_yticks(
        np.arange(
            0,
            max(10, int(np.ceil(counts.max() * 1.27)) + 1),
            5,
        )
    )

    ax2.grid(
        axis="y",
        linestyle="--",
        linewidth=0.5,
        alpha=0.25,
        zorder=0,
    )

    ax2.set_axisbelow(True)

    # --------------------------------------------------
    # Save
    # --------------------------------------------------

    png = OUT / "Fig1_final.png"

    fig.savefig(
        png,
        dpi=DPI,
        bbox_inches=None,
        facecolor="white",
    )

    plt.close(fig)

    print("\nFIGURE 1 COMPLETE")
    print("PNG:", png)


if __name__ == "__main__":
    main()
