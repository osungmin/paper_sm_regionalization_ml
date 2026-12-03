#!/usr/bin/env python3
"""
Final Figure 2: Distance-based soil moisture transferability.

(a) Donor-target distance vs nrmse_sd
(b) Donor-target distance vs anomaly correlation
(c) Within-target Spearman correlation distributions

No distance binning, median curves, or IQR shading.
Equal panel widths. Logarithmic distance axes.

Input:
    modeling/results_final/donor_distance/main/single_donor/scores.csv

Outputs:
    figures/Fig2_final.png
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

BASE = Path(__file__).resolve().parent.parent
ROOT = BASE / "modeling" / "results_final"
INPUT = ROOT / "donor_distance" / "main" / "single_donor" / "scores.csv"
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

N_TARGETS = 35
EXPECTED_PAIRS = 35*34
MIN_PAIRS = 5

COL_nrmse_sd = "#326C94"
COL_ANOM = "#B17647"

# Standalone figure settings (no external style file).
FIG_WIDTH = 12.5
FIG_HEIGHT = 4.9
DPI = 600
FONT_FAMILY = "DejaVu Sans"
FONT_SIZE = 12
TITLE_SIZE = 14
AXIS_LABEL_SIZE = 13
TICK_SIZE = 12
LEGEND_SIZE = 12
ANNOTATION_SIZE = 12
TITLE_PAD = 12
X_LABEL_PAD = 4
Y_LABEL_PAD = 4
# nRMSE is dimensionless if normalized by standard deviation.
NRMSE_LABEL = "nRMSE"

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


def require(condition, message):
    if not condition:
        raise ValueError(message)


def calculate_target_correlations(df):
    records = []

    for target, part in df.groupby("test_id"):
        for metric in ["nrmse_sd", "anomaly_r"]:
            valid = part[
                ["distance_km", metric]
            ].dropna()

            if (
                len(valid) < MIN_PAIRS
                or valid["distance_km"].nunique() < 2
                or valid[metric].nunique() < 2
            ):
                rho = np.nan
                pvalue = np.nan
            else:
                result = spearmanr(
                    valid["distance_km"],
                    valid[metric],
                )
                rho = float(result.statistic)
                pvalue = float(result.pvalue)

            records.append({
                "test_id": target,
                "metric": metric,
                "n_pairs": len(valid),
                "spearman_rho": rho,
                "pvalue": pvalue,
            })

    return pd.DataFrame(records)


def plot_scatter(ax, df, metric, color, title, ylabel):
    data = df[["distance_km", metric]].dropna()

    ax.scatter(
        data["distance_km"],
        data[metric],
        s=17,
        alpha=0.30,
        color=color,
        edgecolors="none",
        rasterized=True,
    )

    ax.set_xscale("log", base=10)
    ax.set_xlim(min(10, data["distance_km"].min() / 1.05),
                max(6000, data["distance_km"].max() * 1.05))
    ax.set_xticks([10, 30, 100, 300, 1000, 3000])
    ax.set_xticklabels(["10", "30", "100", "300", "1,000", "3,000"])

    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", labelrotation=35)

    pooled = float(
        spearmanr(
            data["distance_km"],
            data[metric],
        ).statistic
    )

    ax.text(
        0.97,
        0.96,
        f"Spearman ρ = {pooled:+.2f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=ANNOTATION_SIZE,
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.90,
            "pad": 3,
        },
    )

    ax.set_title(
        title,
        loc="left",
        x=0.0,
        y=1.1,
        fontweight="bold",
        pad=TITLE_PAD,
    )
    ax.set_xlabel("Donor–target distance\n(km)", labelpad=X_LABEL_PAD)
    ax.set_ylabel(ylabel, labelpad=Y_LABEL_PAD)
    ax.grid(axis="y", linestyle="--", alpha=0.20)
    ax.set_axisbelow(True)

    return pooled


def main():
    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    df = pd.read_csv(
        INPUT,
        dtype={"test_id": str, "donor_id": str},
    )

    required = {
        "test_id",
        "donor_id",
        "distance_km",
        "nrmse_sd",
        "anomaly_r",
    }

    require(
        required.issubset(df.columns),
        f"Missing columns: {required - set(df.columns)}",
    )

    for col in ["distance_km", "nrmse_sd", "anomaly_r"]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    ##df = df.loc[df["distance_km"] > 100].copy()

    require(
        len(df) == EXPECTED_PAIRS,
        f"Expected {EXPECTED_PAIRS} pairs, found {len(df)}",
    )

    require(
        df["test_id"].nunique() == N_TARGETS,
        f"Expected {N_TARGETS} targets",
    )

    require(
        np.isfinite(
            df[["distance_km", "nrmse_sd", "anomaly_r"]]
            .to_numpy(float)
        ).all(),
        "Non-finite metric values found",
    )

    require(df[["test_id", "donor_id"]].notna().all().all(), "Missing grid IDs")
    require(not df.duplicated(["test_id", "donor_id"]).any(), "Duplicate donor-target pairs")
    require((df["test_id"] != df["donor_id"]).all(), "Self-donor pairs found")
    require((df.groupby("test_id").size() == N_TARGETS - 1).all(), "Expected 34 donors per target")
    require(set(df["donor_id"]) == set(df["test_id"]), "Donor and target grid sets differ")
    require((df["distance_km"] > 0).all(), "Distances must be positive for log scale")
    require((df["nrmse_sd"] >= 0).all(), "Negative nRMSE found")
    require(df["anomaly_r"].between(-1, 1).all(), "Anomaly correlation outside [-1, 1]")

    corr = calculate_target_correlations(df)

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(FIG_WIDTH, FIG_HEIGHT),
        gridspec_kw={"width_ratios": [1, 1, 1]},
    )

    pooled_nrmse_sd = plot_scatter(
        axes[0],
        df,
        metric="nrmse_sd",
        color=COL_nrmse_sd,
        title=f"(a) {NRMSE_LABEL}",
        ylabel=NRMSE_LABEL,
    )

    pooled_anom = plot_scatter(
        axes[1],
        df,
        metric="anomaly_r",
        color=COL_ANOM,
        title="(b) Anomaly correlation",
        ylabel="Anomaly correlation",
    )

    # Panel (c)
    ax = axes[2]

    metrics = ["nrmse_sd", "anomaly_r"]
    colors = [COL_nrmse_sd, COL_ANOM]
    labels = [
        f"Distance\nvs {NRMSE_LABEL}",
        "Distance\nvs anomaly corr.",
    ]

    distributions = [
        corr.loc[
            corr["metric"] == metric,
            "spearman_rho",
        ].dropna().to_numpy(float)
        for metric in metrics
    ]

    bp = ax.boxplot(
        distributions,
        positions=[1, 2],
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
        medianprops={
            "color": "#222222",
            "linewidth": 2,
        },
        boxprops={
            "edgecolor": "#555555",
            "linewidth": 1.1,
        },
        whiskerprops={
            "color": "#777777",
            "linewidth": 1.1,
        },
        capprops={
            "color": "#777777",
            "linewidth": 1.1,
        },
    )

    rng = np.random.default_rng(42)

    for i, (values, color) in enumerate(
        zip(distributions, colors),
        start=1,
    ):
        require(
            len(values) == N_TARGETS,
            f"Expected {N_TARGETS} target correlations "
            f"for {metrics[i - 1]}, found {len(values)}",
        )

        bp["boxes"][i - 1].set_facecolor(color)
        bp["boxes"][i - 1].set_alpha(0.23)

        ax.scatter(
            i + rng.uniform(-0.13, 0.13, len(values)),
            values,
            s=25,
            color=color,
            alpha=0.72,
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )

        ax.text(
            i,
            1.035,
            f"Median {np.median(values):+.2f}",
            ha="center",
            va="bottom",
            fontsize=ANNOTATION_SIZE,
            color=color,
            fontweight="bold",
        )

    ax.axhline(
        0,
        color="#777777",
        linestyle="--",
        linewidth=1.1,
    )

    ax.set_xlim(0.45, 2.55)
    ax.set_ylim(-1.05, 1.16)
    ax.set_xticks([1, 2], labels)
    ax.set_ylabel("Spearman ρ", labelpad=Y_LABEL_PAD)

    ax.set_title(
        "(c) Correlations by target",
        loc="left",
        x=0.0,
        y=1.1,
        fontweight="bold",
        pad=TITLE_PAD,
    )

    ax.grid(axis="y", linestyle="--", alpha=0.20)
    ax.set_axisbelow(True)

    fig.subplots_adjust(
        left=0.065,
        right=0.985,
        bottom=0.25,
        top=0.83,
        wspace=0.36,
    )

    fig.savefig(
        OUT / "Fig2_final.png",
        dpi=DPI,
        bbox_inches=None,
        facecolor="white",
    )

    plt.close(fig)

    report = [
        "FIGURE 2: DISTANCE-BASED TRANSFERABILITY",
        "=" * 55,
        f"Targets: {N_TARGETS}",
        f"Eligible donor-target pairs: {len(df)}",
        "Distance display: logarithmic",
        "Distance binning: none",
        "",
        f"Pooled distance-nrmse_sd rho: {pooled_nrmse_sd:+.4f}",
        f"Pooled distance-anomaly rho: {pooled_anom:+.4f}",
        "",
        "WITHIN-TARGET CORRELATIONS",
    ]

    for metric, values in zip(metrics, distributions):
        report.extend([
            f"{metric}:",
            f"  Median rho: {np.median(values):+.4f}",
            f"  Positive targets: "
            f"{int((values > 0).sum())}/{len(values)}",
            f"  Negative targets: "
            f"{int((values < 0).sum())}/{len(values)}",
        ])

    report.extend([
        "",
        "NOTES",
        "- Scatterplots show individual donor-target pairs.",
        "- Spearman correlations use original distances.",
        "- Log scaling changes visualization only.",
        "- Pooled and within-target correlations",
        "  represent different statistical comparisons.",
        "- Associations are descriptive, not causal.",
    ])

    text = "\n".join(report)

    print(text)
    print("\nSaved:")
    print(OUT / "Fig2_final.png")


if __name__ == "__main__":
    main()
