#!/usr/bin/env python3
"""
Final Figure 3: Donor-set size and regionalization performance.

(a) nrmse_sd median and interquartile range
(b) Anomaly correlation median and interquartile range
(c) Fraction of targets improved by adding one donor

Full analysis: k = 1,...,10
Displayed figure: k = 1,...,PLOT_MAX_K

Input:
    modeling/results_final/donor_count/scores.csv

Outputs:
    modeling/results_final/figures/Fig3_final.png

No RF retraining.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# ==================================================
# Configuration
# ==================================================

ROOT = Path(__file__).resolve().parent.parent / "modeling" / "results_final"
INPUT = ROOT / "donor_distance" / "main" / "donor_count" / "scores.csv"
OUT = ROOT / "figures"

OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_TARGETS = 35

# Full experimental range: never truncate analysis.
K_VALUES = list(range(1, 11))

# Display range only.
# Change to 10 to show all evaluated donor counts.
PLOT_MAX_K = 10

if not 2 <= PLOT_MAX_K <= max(K_VALUES):
    raise ValueError("PLOT_MAX_K must be between 2 and 10")


# Figure settings (independent of other scripts)
FIG_WIDTH = 12.5
FIG_HEIGHT = 4.4
DPI = 600
FONT_FAMILY = "DejaVu Sans"
FONT_SIZE = 12
TITLE_SIZE = 14
AXIS_LABEL_SIZE = 13
TICK_SIZE = 12
LEGEND_SIZE = 12
ANNOTATION_SIZE = 10
TITLE_X = (-.05, -.05, -.05)
TITLE_Y = (1.1, 1.1, 1.1)
TITLE_PAD = (12, 12, 12)
X_LABEL_PAD = 10
Y_LABEL_PAD = 4
COL_NRMSE = "#245B7A"
COL_NRMSE_IQR = "#527D9C"
COL_ANOM = "#267C70"
COL_ANOM_IQR = "#4D948A"
COL_BAR = "#6388A1"
COL_BEST = "#C54836"
COL_REFERENCE = "#777777"

plt.rcParams.update({
    "font.family": FONT_FAMILY,
    "font.size": FONT_SIZE,
    "axes.titlesize": TITLE_SIZE,
    "axes.labelsize": AXIS_LABEL_SIZE,
    "xtick.labelsize": TICK_SIZE,
    "ytick.labelsize": TICK_SIZE,
    "legend.fontsize": LEGEND_SIZE,
    "savefig.dpi": DPI,
    "savefig.bbox": None,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def check(condition, message):
    if not condition:
        raise ValueError(message)


# ==================================================
# Full-range statistics
# ==================================================

def summarize_by_k(df):
    rows = []

    for k in K_VALUES:
        part = df.loc[df["donor_n"] == k]

        rows.append({
            "donor_n": k,
            "n_targets": len(part),

            "nrmse_sd_p25": float(
                part["nrmse_sd"].quantile(0.25)
            ),
            "nrmse_sd_p50": float(
                part["nrmse_sd"].median()
            ),
            "nrmse_sd_p75": float(
                part["nrmse_sd"].quantile(0.75)
            ),

            "anomaly_r_p25": float(
                part["anomaly_r"].quantile(0.25)
            ),
            "anomaly_r_p50": float(
                part["anomaly_r"].median()
            ),
            "anomaly_r_p75": float(
                part["anomaly_r"].quantile(0.75)
            ),

            "nse_p50": float(
                part["nse"].median()
            ),
        })

    return pd.DataFrame(rows)


def incremental_analysis(df):
    """
    Compare k donors with k-1 donors for the same target.

    delta_nrmse_sd = nrmse_sd(k) - nrmse_sd(k-1)

    Negative delta_nrmse_sd means improvement.
    """

    wide_nrmse_sd = df.pivot(
        index="test_id",
        columns="donor_n",
        values="nrmse_sd",
    )

    wide_anomaly = df.pivot(
        index="test_id",
        columns="donor_n",
        values="anomaly_r",
    )

    rows = []

    for k in range(2, max(K_VALUES) + 1):
        delta_nrmse_sd = wide_nrmse_sd[k] - wide_nrmse_sd[k - 1]
        delta_anomaly = (
            wide_anomaly[k] - wide_anomaly[k - 1]
        )

        rows.append({
            "added_donor_n": k,
            "transition": f"{k-1}→{k}",
            "n_targets": len(delta_nrmse_sd),

            "nrmse_sd_improved_n": int(
                (delta_nrmse_sd < 0).sum()
            ),
            "nrmse_sd_worsened_n": int(
                (delta_nrmse_sd > 0).sum()
            ),
            "nrmse_sd_equal_n": int(
                (delta_nrmse_sd == 0).sum()
            ),
            "nrmse_sd_improved_pct": float(
                100 * (delta_nrmse_sd < 0).mean()
            ),

            "median_delta_nrmse_sd": float(
                delta_nrmse_sd.median()
            ),
            "mean_delta_nrmse_sd": float(
                delta_nrmse_sd.mean()
            ),

            "anomaly_improved_n": int(
                (delta_anomaly > 0).sum()
            ),
            "median_delta_anomaly_r": float(
                delta_anomaly.median()
            ),
        })

    return pd.DataFrame(rows)


# ==================================================
# Plotting
# ==================================================

def make_figure(summary, incremental, best_k, best_nrmse_sd):
    """
    Plot only k <= PLOT_MAX_K.

    Full summary and incremental data remain unchanged.
    """

    plot_summary = summary.loc[
        summary["donor_n"] <= PLOT_MAX_K
    ].copy()

    plot_incremental = incremental.loc[
        incremental["added_donor_n"] <= PLOT_MAX_K
    ].copy()

    k = plot_summary["donor_n"].to_numpy(dtype=int)

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(FIG_WIDTH, FIG_HEIGHT),
        gridspec_kw={
            "width_ratios": [1, 1, 1],
        },
    )

    # ----------------------------------------------
    # (a) Estimation error
    # ----------------------------------------------

    ax = axes[0]

    ax.fill_between(
        k,
        plot_summary["nrmse_sd_p25"].to_numpy(),
        plot_summary["nrmse_sd_p75"].to_numpy(),
        color=COL_NRMSE_IQR,
        alpha=0.17,
        linewidth=0,
        label="25th–75th percentiles",
    )

    ax.plot(
        k,
        plot_summary["nrmse_sd_p50"].to_numpy(),
        color=COL_NRMSE,
        marker="o",
        markersize=5,
        linewidth=2,
        label="Median",
        zorder=3,
    )

    ax.set_xlabel("Number of nearest donors")
    ax.set_ylabel("nRMSE")
    ax.set_title(
        "(a) nRMSE",
        loc="left",
        fontweight="bold",
        x=TITLE_X[0],
        y=TITLE_Y[0],
        pad=TITLE_PAD[0],
    )

    ax.legend(
        fontsize=LEGEND_SIZE,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(.9, 1),
    )

    # ----------------------------------------------
    # (b) Temporal anomaly skill
    # ----------------------------------------------

    ax = axes[1]

    ax.fill_between(
        k,
        plot_summary["anomaly_r_p25"].to_numpy(),
        plot_summary["anomaly_r_p75"].to_numpy(),
        color=COL_ANOM_IQR,
        alpha=0.18,
        linewidth=0,
        label="25th–75th percentiles",
    )

    ax.plot(
        k,
        plot_summary["anomaly_r_p50"].to_numpy(),
        color=COL_ANOM,
        marker="o",
        markersize=5,
        linewidth=2,
        label="Median",
        zorder=3,
    )

    ax.set_xlabel("Number of nearest donors")
    ax.set_ylabel("Anomaly correlation")
    ax.set_title(
        "(b) Anomaly correlation",
        loc="left",
        fontweight="bold",
        x=TITLE_X[1],
        y=TITLE_Y[1],
        pad=TITLE_PAD[1],
    )

    ax.legend(
        fontsize=LEGEND_SIZE,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(.9, 1),
    )
    # ----------------------------------------------
    # (c) Benefit of adding one donor
    # ----------------------------------------------

    ax = axes[2]

    x = plot_incremental[
        "added_donor_n"
    ].to_numpy(dtype=int)

    pct = plot_incremental[
        "nrmse_sd_improved_pct"
    ].to_numpy(dtype=float)

    bars = ax.bar(
        x,
        pct,
        width=0.72,
        color=COL_BAR,
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )

    ax.axhline(
        50,
        color=COL_REFERENCE,
        linestyle="--",
        linewidth=1.1,
        label="50% of targets",
    )

    for bar, n in zip(
        bars,
        plot_incremental["nrmse_sd_improved_n"],
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{int(n)}",
            ha="center",
            va="bottom",
            fontsize=ANNOTATION_SIZE,
        )

    ax.set_xlabel(
        "Number of nearest donors"
    )
    ax.set_ylabel(
        "Improved targets (%)"
    )
    ax.set_ylim(0, max(100, float(pct.max()) + 9))
    ax.set_yticks([0, 20, 40, 60, 80, 100])

    ax.set_title(
        "(c) Performance improvement",
        loc="left",
        fontweight="bold",
        x=TITLE_X[2],
        y=TITLE_Y[2],
        pad=TITLE_PAD[2],
    )

    ax.legend(
        fontsize=LEGEND_SIZE,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(1, 1),
    )

    # ----------------------------------------------
    # Shared formatting
    # ----------------------------------------------

    for ax in axes:
        ax.xaxis.labelpad = X_LABEL_PAD
        ax.yaxis.labelpad = Y_LABEL_PAD
        ax.set_xticks(
            range(1, PLOT_MAX_K + 1)
        )
        ax.set_xlim(
            0.5,
            PLOT_MAX_K + 0.5,
        )
        ax.grid(
            axis="y",
            linestyle="--",
            linewidth=0.55,
            alpha=0.22,
        )
        ax.set_axisbelow(True)

    axes[0].yaxis.set_major_locator(
        MaxNLocator(nbins=6)
    )
    axes[1].yaxis.set_major_locator(
        MaxNLocator(nbins=6)
    )

    axes[0].set_ylim(0.8, 1.8)
    axes[1].set_ylim(0.2, 0.8)

    fig.subplots_adjust(
        left=0.065,
        right=0.98,
        bottom=0.23,
        top=0.82,
        wspace=0.36,
    )

    png = OUT / "Fig3_final.png"

    fig.savefig(
        png,
        dpi=DPI,
        bbox_inches=None,
        facecolor="white",
    )
    plt.close(fig)

    return png


# ==================================================
# Main
# ==================================================

def main():

    if not INPUT.exists():
        raise FileNotFoundError(
            f"Missing input: {INPUT}"
        )

    df = pd.read_csv(
        INPUT,
        dtype={"test_id": str},
    )

    required = {
        "test_id",
        "strategy",
        "donor_n",
        "nrmse_sd",
        "anomaly_r",
        "nse",
    }

    check(
        required.issubset(df.columns),
        f"Missing columns: {required - set(df.columns)}",
    )

    df = df.loc[
        df["strategy"] == "GeoNear"
    ].copy()

    check(
        len(df) == 350,
        f"Expected 350 rows, found {len(df)}",
    )

    check(
        df["test_id"].nunique() == EXPECTED_TARGETS,
        "Expected 35 target grids",
    )

    check(
        not df.duplicated(
            ["test_id", "donor_n"]
        ).any(),
        "Duplicate target-k combinations",
    )

    check(
        set(df["donor_n"]) == set(K_VALUES),
        "Expected donor counts k=1,...,10",
    )

    for target, part in df.groupby("test_id"):
        check(
            set(part["donor_n"]) == set(K_VALUES),
            f"Missing donor counts for {target}",
        )

    check(
        np.isfinite(
            df[["nrmse_sd", "anomaly_r", "nse"]]
            .to_numpy(dtype=float)
        ).all(),
        "Non-finite evaluation metrics",
    )

    check((df["nrmse_sd"] >= 0).all(), "Negative nRMSE values")
    check(df["anomaly_r"].between(-1, 1).all(), "Anomaly correlation outside [-1, 1]")

    # Full-range statistics: k=1,...,10.
    summary = summarize_by_k(df)
    incremental = incremental_analysis(df)

    # IMPORTANT:
    # Compute best_k from the full summary.
    # Do not use plot_summary here.
    best_index = summary["nrmse_sd_p50"].idxmin()

    best_k = int(
        summary.loc[best_index, "donor_n"]
    )

    best_nrmse_sd = float(
        summary.loc[best_index, "nrmse_sd_p50"]
    )

    # Figure uses the display range only.
    png = make_figure(
        summary,
        incremental,
        best_k,
        best_nrmse_sd,
    )

    # ----------------------------------------------
    # Full-range statistics report
    # ----------------------------------------------

    first_addition = incremental.loc[
        incremental["added_donor_n"] == 2
    ].iloc[0]

    second_addition = incremental.loc[
        incremental["added_donor_n"] == 3
    ].iloc[0]

    last_addition = incremental.loc[
        incremental["added_donor_n"] == 10
    ].iloc[0]

    lines = [
        "FINAL FIGURE 3 STATISTICS",
        "=" * 48,
        "Strategy: GeoNear",
        "Buffer: not independently verified from scores.csv",
        "Target grids: 35",
        "Full analysis: k=1,...,10",
        f"Figure display: k=1,...,{PLOT_MAX_K}",
        "RF models: 350",
        "",
        "LOWEST CROSS-TARGET MEDIAN nrmse_sd",
        f"k = {best_k}",
        f"Median nrmse_sd = {best_nrmse_sd:.6f}",
        "",
        "DONOR ADDITIONS",
        f"k=1 to k=2 improved: "
        f"{int(first_addition['nrmse_sd_improved_n'])}/35",
        f"Median paired delta nrmse_sd: "
        f"{first_addition['median_delta_nrmse_sd']:+.6f}",
        "",
        f"k=2 to k=3 improved: "
        f"{int(second_addition['nrmse_sd_improved_n'])}/35",
        f"Median paired delta nrmse_sd: "
        f"{second_addition['median_delta_nrmse_sd']:+.6f}",
        "",
        f"k=9 to k=10 improved: "
        f"{int(last_addition['nrmse_sd_improved_n'])}/35",
        f"Median paired delta nrmse_sd: "
        f"{last_addition['median_delta_nrmse_sd']:+.6f}",
        "",
        "INTERPRETATION",
        "- Panel (a) uses cross-target medians.",
        "- Panel (c) uses paired target-level changes.",
        "- The lowest cross-target median nrmse_sd does not",
        "  necessarily imply consistent improvement across targets.",
        "- Donor count and training sample size",
        "  increase together.",
        "- Figure truncation is for display only;",
        "  k=9 and k=10 remain in the analysis.",
        "- Station-level independence is unverified.",
    ]

    report = "\n".join(lines)

    print("\n" + report)
    print("\nFIGURE 3 COMPLETE")
    print("PNG:", png)


if __name__ == "__main__":
    main()
