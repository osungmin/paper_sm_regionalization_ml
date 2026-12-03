#!/usr/bin/env python3
"""Figure 4: fixed-size donor composition and regionalization performance.

Reads donor_index.py results. No RF fitting.
One point = one target's Spearman correlation across its sampled donor sets,
calculated separately for each scenario. Responses: absolute NRMSE (not ΔNRMSE) and anomaly correlation.
Produces one two-panel figure for a selected k (default: 3).
Use --k 5 or --scenario buffer50 for supplementary checks.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent / "modeling" / "results_final"
ROOT = BASE / "donor_index"
OUT = BASE / "figures"
SOURCE = ROOT / "main" / "main_indices" / "combinations"
K_VALUES = (3, 5)
N_TARGETS = 35
RESPONSES = ("nrmse_sd", "anomaly_r")
VARIABLES = ["mean_donor_distance_km", "mean_climate_log_precip_dissimilarity",
             "mean_climate_log_aridity_dissimilarity", "mean_climate_distance",
             "mean_meteorological_reduced_distance", "mean_sm_dissimilarity"]
LABELS = ["Geographic\ndistance", "Log\nprecipitation", "Log\naridity",
          "Climatic\n(combined)", "Meteo\n(combined)", "Soil moisture\nmean"]
COLORS = ["#777777", "#91B9D5", "#91B9D5", "#427DA8", "#427DA8", "#C88C56"]

FIG_WIDTH = 12.5
FIG_HEIGHT = 4.7
DPI = 600
FONT_FAMILY = "DejaVu Sans"
FONT_SIZE = 12
TITLE_SIZE = 14
AXIS_LABEL_SIZE = 13
TICK_SIZE = 10
LEGEND_SIZE = 12
ANNOTATION_SIZE = 10
TITLE_X = (0.0, 0.0)
TITLE_Y = (1.05, 1.05)
TITLE_PAD = (12, 12)
X_TICK_PAD = 4
Y_LABEL_PAD = 4

plt.rcParams.update({
    "font.family": FONT_FAMILY, "font.size": FONT_SIZE,
    "axes.titlesize": TITLE_SIZE, "axes.labelsize": AXIS_LABEL_SIZE,
    "xtick.labelsize": TICK_SIZE, "ytick.labelsize": TICK_SIZE,
    "legend.fontsize": LEGEND_SIZE, "savefig.dpi": DPI,
    "savefig.bbox": None,
    "axes.spines.top": False, "axes.spines.right": False,
})


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_data(response, k):
    df = pd.read_csv(SOURCE / "target_correlations.csv", dtype={"test_id": str})
    inventory = pd.read_csv(SOURCE / "sampling_summary.csv", dtype={"test_id": str})
    manifest = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    cap = int(manifest["max_combinations"])
    check(cap >= 3, "Invalid combination cap")
    ks = (int(manifest["k"]),)
    check(ks[0] == k, f"Manifest donor count {ks[0]} does not match requested k={k}")
    df = df.loc[df.response.eq(response) & df.predictor.isin(VARIABLES) &
                df.donor_n.isin(ks)].copy()
    key = ["test_id", "donor_n", "predictor"]
    check(inventory.test_id.notna().all(), "Missing target ID in inventory")
    ids = sorted(inventory.test_id.unique())
    check(len(ids) == N_TARGETS, "Expected 35 targets")
    expected = {(t, k, v) for t in ids for k in ks for v in VARIABLES}
    check(not df.duplicated(key).any() and set(df[key].itertuples(index=False, name=None)) == expected,
          "Missing or duplicated target/k/predictor correlations")
    check(not inventory.duplicated(["test_id", "donor_n"]).any(), "Duplicate sampling records")
    check(set(inventory[["test_id", "donor_n"]].itertuples(index=False, name=None)) ==
          {(t,k) for t in ids for k in ks}, "Incomplete sampling inventory")
    check(np.array_equal(inventory.n_sampled.to_numpy(), np.minimum(inventory.n_possible, cap).to_numpy()),
          "Sampling inventory does not match the manifest cap")
    df = df.merge(inventory[["test_id", "donor_n", "n_sampled"]],
                  on=["test_id", "donor_n"], validate="many_to_one").sort_values(key)
    check(df.n_combinations.eq(df.n_sampled).all(), "Correlation sample count mismatch")
    df["spearman_rho"] = pd.to_numeric(df.spearman_rho, errors="raise")
    finite = df.spearman_rho.dropna().to_numpy(float)
    check(np.isfinite(finite).all() and (np.abs(finite) <= 1 + 1e-10).all(), "Invalid Spearman correlations")
    return df, cap


def make_figure(k):
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH, FIG_HEIGHT), sharey=True)
    rows, frames = [], []
    for i, (ax, response) in enumerate(zip(axes, RESPONSES)):
        df, cap = load_data(response, k)
        sub = df[df.donor_n.eq(k)].copy()
        frames.append(sub)
        metric_label = "nRMSE" if response == "nrmse_sd" else "Anomaly correlation"
        values = [sub.loc[sub.predictor.eq(v), "spearman_rho"].dropna().to_numpy(float)
                  for v in VARIABLES]
        check(all(len(v) for v in values), f"No valid correlation for k={k}, {response}")
        pos = np.arange(1, len(VARIABLES) + 1)
        bp = ax.boxplot(values, positions=pos, widths=.52, patch_artist=True,
                        showfliers=False, whis=(5, 95),
                        medianprops={"color": "#222222", "linewidth": 2},
                        boxprops={"edgecolor": "#555555"},
                        whiskerprops={"color": "#777777"}, capprops={"color": "#777777"})
        # Fixed jitter by target, identical across panels for each predictor.
        rng = np.random.default_rng(42)
        ids = sorted(sub.test_id.unique())
        for p, v, color, patch, name in zip(pos, values, COLORS, bp["boxes"], VARIABLES):
            patch.set_facecolor(color)
            patch.set_alpha(.22)
            points = sub[sub.predictor.eq(name)].set_index("test_id").reindex(ids)
            y = points.spearman_rho.to_numpy(float)
            valid = np.isfinite(y)
            jitter = rng.uniform(-.13, .13, len(ids))
            ax.scatter(p + jitter[valid], y[valid], s=24, color=color,
                       alpha=.78, edgecolor="white", linewidth=.35, zorder=3)
            med = float(np.median(v))
            ax.text(p, 1.035, f"{med:+.2f}", ha="center", va="bottom",
                    fontsize=ANNOTATION_SIZE, color="black", fontweight="bold")
            rows.append({"donor_n": k, "predictor": name, "response": response,
                         "median_rho": med, "q25_rho": np.quantile(v, .25),
                         "q75_rho": np.quantile(v, .75), "positive_n": int((v>0).sum()),
                         "negative_n": int((v<0).sum()), "valid_n": len(v)})
        ax.axhline(0, color="#777777", linestyle="--", linewidth=1.1)
        ax.set_xticks(pos, LABELS)
        ax.tick_params(axis="x", labelsize=TICK_SIZE, pad=X_TICK_PAD)
        ax.set_xlim(.45, len(VARIABLES)+.55)
        ax.set_ylim(-1.05, 1.16)
        ax.set_yticks(np.arange(-1, 1.01, .5))
        ax.set_title(f"({chr(97+i)}) Dissimilarity vs {metric_label}",
                    loc="left", fontweight="bold",
                    x=TITLE_X[i], y=TITLE_Y[i], pad=TITLE_PAD[i])        
        ax.grid(axis="y", linestyle="--", alpha=.22)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Spearman ρ", labelpad=Y_LABEL_PAD)
    fig.subplots_adjust(left=.085, right=.985, bottom=.15, top=.85, wspace=.13)
    # Separate scenario and all-index outputs to avoid overwriting.
    suffix = "" if SOURCE.parts[-3] == "main" else "_" + SOURCE.parts[-3]
    if SOURCE.parts[-2] == "all_indices":
        suffix += "_all_indices"
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"Fig4_final{suffix}.png", dpi=DPI,
                bbox_inches=None, facecolor="white")
    plt.close(fig)
    summary = pd.DataFrame(rows)
    buffer_km = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))["buffer"]
    text = ("FIGURE 4: FIXED-SIZE DONOR COMPOSITION\n"
            f"35 targets; k={k}; up to {cap} distinct combinations per target.\n"
            f"Buffer: >{buffer_km:g} km.\n"
            "Each point is a within-target Spearman correlation.\n"
            "Dissimilarity = mean of individual donor-target dissimilarities, not distance to a donor centroid.\n"
            "Panel (a): Positive rho indicates that larger mean dissimilarity is associated with higher NRMSE.\n"
            "Panel (b): Negative rho indicates that larger mean dissimilarity is associated with lower anomaly correlation.\n"
            "Boxes: IQR; whiskers: 5th–95th percentiles; numbers: medians.\n"
            "Overlapping sets are not independent; associations are descriptive, not causal.\n"
            "Target SM is used retrospectively for diagnostics, not random donor selection.\n"
            "Undefined correlations are omitted; valid_n is reported.\n\n" + summary.to_string(index=False))
    print(text)
    print("\nFIGURE 4 COMPLETE:", OUT / f"Fig4_final{suffix}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, choices=K_VALUES, default=None,
                        help="Donor count to display (default: 3)")
    parser.add_argument("--scenario", choices=("main", "buffer50", "k5", "rf_flexible", "rf_regularized"), default=None)
    parser.add_argument("--all-indices", action="store_true", help="Read the all-index run, still plot the six main indices")
    args = parser.parse_args()
    global SOURCE
    scenario = args.scenario or ("k5" if args.k == 5 else "main")
    SOURCE = ROOT / scenario / ("all_indices" if args.all_indices else "main_indices") / "combinations"
    expected_k = 5 if scenario == "k5" else 3
    if args.k is not None and args.k != expected_k:
        parser.error("--k conflicts with --scenario")
    make_figure(expected_k)


if __name__ == "__main__":
    main()
