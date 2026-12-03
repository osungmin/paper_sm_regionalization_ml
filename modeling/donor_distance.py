#!/usr/bin/env python3
"""SoMoBench Asia — Fig. 1–3 and common RF/data utilities.

Run: python donor_distance.py --jobs 4
     python donor_distance.py --sensitivity --jobs 4
     python donor_distance.py --scenario buffer50 --jobs 4

Default: all directed single-donor pairs (no buffer), and 1–10 geographically
nearest donors outside 100 km. Optional one-factor sensitivity: 50 km buffer,
flexible/regularized RF, fixed total 730 samples, and 250 km cluster holdout.
The second script, donor_index.py, imports this file; no old scripts required.
All outputs are CSVs, not figures. Default output is results_final.
Existing incompatible results are protected by manifest checks; use --reuse
with a separate legacy directory to import compatible old scores.
Compatible old scores are reused by exact ORDERED donor list, target and RF/
training budget, after input fingerprint and configuration checks. Do not run
multiple processes against the same --out directory at the same time.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import platform
import sqlite3
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor

DEFAULT_ROOT = Path("/Volumes/SSD_O/somobench/SoMoBench_v1.0")
DEFAULT_OUT = Path(__file__).resolve().parent / "results_final"
CODE_VERSION = "4.0-clean"
# Only the exact uploaded v3.0 script is known to have identical main experiments.
LEGACY_MAIN_SCRIPT_SHA256 = "e5f41f10ac890d78b8b287dd80f5e10dfde0079f3ea13c6ec9fae03a4758e669"

MET = ("tp", "t2m", "qair", "ssrd")

FEATURES = (
    "tp_lag1", "tp_7d",
    "t2m_lag1", "t2m_7d",
    "qair_lag1", "qair_7d",
    "ssrd_lag1", "ssrd_7d",
    "tp_30d", "t2m_30d",
    "doy_sin", "doy_cos",
)

METEO_FEATURES = tuple(f for f in FEATURES if not f.startswith("doy_"))
CANDIDATE_N = 10

CLIMATE = (
    "log_aridity",
    "temp_mean_c",
    "log_precip",
    "precip_seasonality",
    "freeze_fraction",
)

BUFFER_KM = 100.0
MAX_K = 10
SELECTION_K = (3, 5)
SEED = 42
MIN_DAYS = 730

RF_PARAMS = dict(
    n_estimators=60,
    max_depth=15,
    min_samples_leaf=18,
    max_features=0.85,
    max_samples=0.85,
    bootstrap=True,
    random_state=42,
    n_jobs=1,
)

ALT_RF_PARAMS = {**RF_PARAMS, "n_estimators": 120, "max_depth": None,
                 "min_samples_leaf": 5, "max_features": 1.0,
                 "max_samples": None}

# Retain the original alternative (more flexible) and add a more regularized RF.
# These are sensitivity configurations, not tuned for the held-out targets.
REGULARIZED_RF_PARAMS = {**RF_PARAMS, "max_depth": 8, "min_samples_leaf": 36}
SENSITIVITY_RF_PARAMS = {
    "main": RF_PARAMS,
    "more_flexible": ALT_RF_PARAMS,
    "more_regularized": REGULARIZED_RF_PARAMS,
}

METRICS = ("nrmse_sd", "ubnrmse_sd", "anomaly_r")
SENSITIVITY_BUFFERS = (50.0,)
OLD_BASE_SHA = {LEGACY_MAIN_SCRIPT_SHA256, "f8ea5ffb1e21e33704446c5a365b37bddc98985811e695afd8fdab57e3cea16f"}
OLD_COMPOSITION_SHA = "65f5b7010e649f254af6c2b91732b612ec734cdab5b249f13236a02f23441df6"
OLD_INDEX_SHA = "9cd5731ddf22efc61a2b7493d217de5ce0396e8590c25060abadcb7acccc62fe"
FIT_METRIC_COLUMNS = ("n_eval", "rmse", "anomaly_r", "nse", "mean_bias", "abs_mean_bias",
    "nrmse_sd", "raw_r", "obs_mean", "pred_mean", "obs_sd", "pred_sd", "sd_ratio",
    "oracle_mean_corrected_nse", "bias_nse_penalty")


def read_table(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Run preceding stages first."
        )
    return pd.read_csv(path, dtype={"test_id": str, "grid_id": str, "donor_id": str, "donor_ids": str})


def coordinates(gid):
    lat, lon = str(gid).split("_")
    return float(lat), float(lon)


def haversine(a, b):
    lat1, lon1 = np.radians(coordinates(a))
    lat2, lon2 = np.radians(coordinates(b))
    q = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin((lon2 - lon1) / 2) ** 2
    )
    return float(
        6371.0088 * 2 *
        np.arcsin(np.sqrt(np.clip(q, 0, 1)))
    )


def nearest(target, pool, buffer_km=BUFFER_KM):
    return sorted(
        (
            (gid, haversine(target, gid))
            for gid in pool
            if gid != target
            and haversine(target, gid) > buffer_km
        ),
        key=lambda x: (x[1], x[0]),
    )


def seed_for(*parts):
    value = "|".join(map(str, parts)).encode()
    return int.from_bytes(
        hashlib.sha256(value).digest()[:4], "little"
    )


def monthly_order(months, n_days, seed):
    rng = np.random.default_rng(seed)
    groups = [
        rng.permutation(
            np.flatnonzero(months == month)
        ).tolist()
        for month in range(1, 13)
    ]

    selected = []
    start_month = seed % 12

    while len(selected) < n_days:
        found = False
        for k in range(12):
            j = (start_month + k) % 12
            if groups[j]:
                selected.append(groups[j].pop())
                found = True
                if len(selected) == n_days:
                    break
        if not found:
            break

    if len(selected) != n_days:
        raise ValueError("Insufficient training days")

    return np.asarray(selected, dtype=int)


def read_daily(path):
    df = pd.read_csv(path)

    if "date" not in df.columns:
        raise ValueError(f"Missing date column: {path}")

    df["date"] = pd.to_datetime(
        df["date"], errors="raise"
    )
    df = df.set_index("date").sort_index()

    if df.index.has_duplicates:
        raise ValueError(f"Duplicate dates: {path}")

    return df


@lru_cache(maxsize=100)
def forcing_frame(root, gid):
    path = (
        Path(root) / "forcing" /
        f"IDX_{gid}_forcing.csv"
    )
    forcing = read_daily(path)
    # Insert missing calendar days as NaN (never impute); lags remain calendar-day lags.
    forcing = forcing.asfreq("D")

    missing = set(MET) - set(forcing.columns)
    if missing:
        raise ValueError(f"{gid}: missing forcing {missing}")

    for name in MET:
        forcing[name] = pd.to_numeric(
            forcing[name], errors="coerce"
        )

    previous = forcing[list(MET)].shift(1)
    X = pd.DataFrame(index=forcing.index)

    for name in MET:
        X[f"{name}_lag1"] = previous[name]
        roll = previous[name].rolling(7, min_periods=7)
        X[f"{name}_7d"] = (
            roll.sum() if name == "tp" else roll.mean()
        )

    X["tp_30d"] = (
        previous["tp"].rolling(30, min_periods=30).sum()
    )
    X["t2m_30d"] = (
        previous["t2m"].rolling(30, min_periods=30).mean()
    )

    doy = X.index.day_of_year.to_numpy()
    X["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    X = X.loc[
        (X.index.year >= 2001)
        & (X.index.year <= 2024)
    ]

    return forcing, X


@lru_cache(maxsize=100)
def load_grid(root, gid):
    target_path = (
        Path(root) / "target" / "layer1" /
        f"IDX_{gid}_l1.dat"
    )

    if not target_path.exists():
        return None

    _, X = forcing_frame(root, gid)
    target = read_daily(target_path)

    if "soilm" not in target.columns:
        raise ValueError(f"Missing soilm: {target_path}")

    target["soilm"] = pd.to_numeric(
        target["soilm"], errors="coerce"
    )

    data = X.join(target[["soilm"]], how="inner")
    data = (
        data.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=list(FEATURES) + ["soilm"])
    )

    if len(data) < MIN_DAYS:
        return None

    return {
        "X": data[list(FEATURES)].to_numpy(
            dtype=np.float32
        ),
        "y": data["soilm"].to_numpy(dtype=np.float32),
        "months": data.index.month.to_numpy(),
        "dates": data.index.to_numpy(dtype="datetime64[D]"),
    }


@lru_cache(maxsize=100)
def training_sample(root, gid):
    g = load_grid(root, gid)
    if g is None:
        raise ValueError(f"Cannot load donor {gid}")

    idx = monthly_order(
        g["months"], MIN_DAYS,
        seed_for(SEED, gid, "training")
    )
    return g["X"][idx], g["y"][idx]


def train_arrays(root, donor_ids):
    samples = [
        training_sample(root, gid) for gid in donor_ids
    ]
    X = np.concatenate([s[0] for s in samples])
    y = np.concatenate([s[1] for s in samples])
    return X, y


def evaluate(obs, pred, months):
    obs = np.asarray(obs, dtype=float)
    pred = np.asarray(pred, dtype=float)
    months = np.asarray(months)

    err = pred - obs
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))

    obs_var = float(np.var(obs))
    obs_sd = float(np.std(obs))
    pred_sd = float(np.std(pred))

    nse = (
        float(1 - np.mean(err ** 2) / obs_var)
        if obs_var > 0 else np.nan
    )

    obs_a = obs.copy()
    pred_a = pred.copy()

    for month in range(1, 13):
        mask = months == month
        if np.any(mask):
            obs_a[mask] -= obs[mask].mean()
            pred_a[mask] -= pred[mask].mean()

    anomaly_r = (
        float(np.corrcoef(obs_a, pred_a)[0, 1])
        if np.std(obs_a) > 0 and np.std(pred_a) > 0
        else np.nan
    )

    raw_r = (
        float(np.corrcoef(obs, pred)[0, 1])
        if obs_sd > 0 and pred_sd > 0
        else np.nan
    )

    corrected = (
        float(1 - np.mean((err - bias) ** 2) / obs_var)
        if obs_var > 0 else np.nan
    )

    return {
        "n_eval": int(len(obs)),
        "rmse": rmse,
        "anomaly_r": anomaly_r,
        "nse": nse,
        "mean_bias": bias,
        "abs_mean_bias": abs(bias),
        "nrmse_sd": rmse / obs_sd if obs_sd > 0 else np.nan,
        "raw_r": raw_r,
        "obs_mean": float(np.mean(obs)),
        "pred_mean": float(np.mean(pred)),
        "obs_sd": obs_sd,
        "pred_sd": pred_sd,
        "sd_ratio": pred_sd / obs_sd if obs_sd > 0 else np.nan,
        "oracle_mean_corrected_nse": corrected,
        "bias_nse_penalty": (
            bias ** 2 / obs_var if obs_var > 0 else np.nan
        ),
    }


def fit_transfer(root, target, donors, rf_params=None, fixed_total=None):
    if target in donors or len(set(donors)) != len(donors):
        raise ValueError(f"Invalid donor set: {target}, {donors}")
    g = load_grid(root, target)
    if fixed_total is None:
        X, y = train_arrays(root, donors)
    else:
        # The fixed-budget sensitivity distributes the same total number of
        # samples as evenly as possible across donors. Each sample is a prefix
        # of the original reproducible month-balanced sample.
        q, r = divmod(fixed_total, len(donors))
        if q < 1 or q + bool(r) > MIN_DAYS:
            raise ValueError("Invalid fixed training budget")
        parts = [(training_sample(root, d), q + (i < r))
                 for i, d in enumerate(donors)]
        X = np.concatenate([a[0][:n] for a, n in parts])
        y = np.concatenate([a[1][:n] for a, n in parts])
    rf = RandomForestRegressor(**(RF_PARAMS if rf_params is None else rf_params))
    rf.fit(X, y)
    pred = rf.predict(g["X"])
    return evaluate(g["y"], pred, g["months"])


def get_metadata(root):
    path = (
        Path(root) /
        "SoMoBench_global_metadata_v1.csv"
    )
    df = pd.read_csv(path, dtype={"grid_id": str})

    layer = (
        df["layer"].astype(str).str.lower()
        .str.replace(r"[^a-z0-9]", "", regex=True)
    )
    region = (
        df["region"].astype(str).str.lower()
        .str.replace(r"[^a-z]", "", regex=True)
    )

    df = df.loc[
        layer.isin(["1", "l1", "layer1"])
        & region.isin(["asia", "asian"])
    ].copy()

    if df["grid_id"].duplicated().any():
        raise ValueError("Duplicate Asian layer-1 grid IDs")

    return df.set_index("grid_id")


def clusters(ids, threshold):
    parent = list(range(len(ids)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, a in enumerate(ids):
        for j in range(i + 1, len(ids)):
            if haversine(a, ids[j]) <= threshold:
                parent[find(j)] = find(i)

    groups = {}
    for i, gid in enumerate(ids):
        groups.setdefault(find(i), []).append(gid)

    ordered = sorted(
        groups.values(),
        key=lambda g: (-len(g), min(g))
    )

    labels = {}
    rows = []

    for i, group in enumerate(ordered, 1):
        label = f"C{i:02d}"
        for gid in group:
            labels[gid] = label

        rows.append({
            "threshold_km": threshold,
            "cluster": label,
            "n_grids": len(group),
            "grid_ids": ";".join(sorted(group)),
        })

    return labels, rows


def climate_descriptors(root, gid, meta):
    forcing, _ = forcing_frame(root, gid)
    forcing = forcing.loc[
        (forcing.index.year >= 2001)
        & (forcing.index.year <= 2024)
    ]

    # ERA5 tp is assumed to be in meters/day.
    p_mm = (
        pd.to_numeric(forcing["tp"], errors="coerce")
        .clip(lower=0) 
    )

    monthly = (
        p_mm.groupby(p_mm.index.month)
        .mean()
        .reindex(range(1, 13))
    )

    dryness = float(meta["dryness_index"])
    if not np.isfinite(dryness) or dryness <= 0 or monthly.isna().any():
        raise ValueError(f"Invalid climate data: {gid}")

    temp = pd.to_numeric(
        forcing["t2m"], errors="coerce"
    )

    return {
        "grid_id": gid,
        "log_aridity": float(np.log(dryness)),
        "temp_mean_c": float(meta["temp_mean_c"]),
        "log_precip": float(np.log1p(p_mm.mean())),
        "precip_seasonality": float(
            monthly.std(ddof=0) / monthly.mean()
        ) if monthly.mean() > 0 else 0.0,
        "freeze_fraction": float(
            (temp.dropna() < 273.15).mean()
        ),
    }


def predictor_descriptors(root, gid):
    _, X = forcing_frame(root, gid)
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.dropna(subset=list(FEATURES))

    if len(X) < MIN_DAYS:
        raise ValueError(f"Insufficient forcing: {gid}")

    row = {"grid_id": gid}

    for name in METEO_FEATURES:
        row[f"mean_{name}"] = float(X[name].mean())
        row[f"sd_{name}"] = float(X[name].std(ddof=0))

    return row


def data_fingerprint(root, ids):
    """Hash the actual input files, not just their paths, for safe resumption."""
    root = Path(root)
    files = [root / "SoMoBench_global_metadata_v1.csv"]
    for gid in ids:
        files.extend([root / "forcing" / f"IDX_{gid}_forcing.csv",
                      root / "target" / "layer1" / f"IDX_{gid}_l1.dat"])
    h = hashlib.sha256()
    for path in files:
        h.update(str(path.relative_to(root)).encode())
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
    return h.hexdigest()


def safe_rho(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return np.nan, len(x)
    return float(spearmanr(x, y)[0]), len(x)


def rho_summary(df, keys):
    return df.groupby(keys, dropna=False).agg(
        median_rho=("spearman_rho", "median"),
        q25_rho=("spearman_rho", lambda x: x.quantile(.25)),
        q75_rho=("spearman_rho", lambda x: x.quantile(.75)),
        positive_n=("spearman_rho", lambda x: int((x > 0).sum())),
        negative_n=("spearman_rho", lambda x: int((x < 0).sum())),
        valid_n=("spearman_rho", "count"),
    ).reset_index()


def metric_summary(df, keys):
    agg = {"n_targets": ("test_id", "nunique")}
    for col in METRICS:
        agg[f"median_{col}"] = (col, "median")
        agg[f"q25_{col}"] = (col, lambda x: x.quantile(.25))
        agg[f"q75_{col}"] = (col, lambda x: x.quantile(.75))
        agg[f"valid_n_{col}"] = (col, "count")
    result = df.groupby(keys, dropna=False).agg(**agg).reset_index()
    # Readable alias for the SD-normalized RMSE (the original field is retained).
    result["median_nrmse"] = result["median_nrmse_sd"]
    return result

# -----------------------------------------------------------------------------
# Common preparation and exact-fit cache. Used by both scripts.
# -----------------------------------------------------------------------------
def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def input_versions():
    return dict(numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                scikit_learn=sklearn.__version__)


def prepare_inputs(args):
    """The original 35 grids, forcing descriptors, and evaluation dates."""
    root, out = str(args.root), args.out
    meta = get_metadata(root)
    ids = sorted(g for g, r in meta.iterrows()
                 if float(r['n_valid_days']) >= MIN_DAYS and load_grid(root, g) is not None)
    require(len(ids) == 35, f'Expected 35 Asian grids, found {len(ids)}')
    signature = dict(code_version=CODE_VERSION, script_sha256=sha(__file__),
                     data_root=root, eligible_grid_ids=ids,
                     data_fingerprint=data_fingerprint(root, ids), features=list(FEATURES),
                     climate_variables=list(CLIMATE), donor_training_days=MIN_DAYS,
                     rf=RF_PARAMS, sensitivity_rf_configurations=SENSITIVITY_RF_PARAMS,
                     seed=SEED, **input_versions())
    folder = out / 'data'
    manifest_path = folder / 'manifest.json'
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        require(all(manifest.get(k) == v for k, v in signature.items()),
                'Input/code/library manifest changed; use a fresh --out directory')
        for name, digest in manifest['tables_sha256'].items():
            require(sha(folder / name) == digest, f'Prepared table changed: {name}')
        return ids, read_table(folder/'observed_sm_summary.csv').set_index('grid_id'), manifest
    require(not out.exists() or not any(out.iterdir()),
            'Output exists without a verified data manifest; choose a fresh --out')
    climate = pd.DataFrame([climate_descriptors(root, g, meta.loc[g]) for g in ids])
    meteo = pd.DataFrame([predictor_descriptors(root, g) for g in ids])
    obs = []
    for g in ids:
        a = load_grid(root, g)
        sd = float(np.std(a['y'], dtype=float))
        require(sd > 0, f'Zero target variance: {g}')
        obs.append(dict(grid_id=g, n_eval=len(a['y']), obs_mean=float(np.mean(a['y'], dtype=float)),
                        obs_sd=sd, date_start=str(a['dates'].min()), date_end=str(a['dates'].max())))
    obs = pd.DataFrame(obs)
    labels = {}; cluster_rows = []
    for threshold in (100,250,500):
        labels[threshold], rows = clusters(ids, threshold)
        cluster_rows.extend(rows)
    audits = []
    for g in ids:
        ranked = nearest(g, ids, 0)
        outside = [(d, km) for d, km in ranked if km > BUFFER_KM]
        require(len(outside) >= MAX_K, f'Insufficient main donors for {g}')
        audits.append(dict(grid_id=g, lat=coordinates(g)[0], lon=coordinates(g)[1],
                           **{f'cluster_{b}':labels[b][g] for b in labels},
                           nearest_km=ranked[0][1], nearest_buffered_km=outside[0][1],
                           n_within_100km=sum(km <= 100 for _,km in ranked),
                           n_buffered_donors=len(outside),
                           n_within_50km=sum(km <= 50 for _,km in ranked)))
    tables = {'eligible_grids.csv':meta.loc[ids].reset_index(),
              'climate_features.csv':climate, 'predictor_descriptors.csv':meteo,
              'observed_sm_summary.csv':obs, 'grid_audit.csv':pd.DataFrame(audits),
              'cluster_summary.csv':pd.DataFrame(cluster_rows),
              'target_pair_distances.csv':pd.DataFrame([dict(grid_a=a,grid_b=b,distance_km=haversine(a,b))
                           for i,a in enumerate(ids) for b in ids[i+1:]])}
    for table, name in ((climate, 'climate_scaling.csv'),(meteo,'predictor_scaling.csv')):
        features = table.drop(columns='grid_id')
        tables[name] = pd.DataFrame(dict(feature=features.columns, mean=features.mean().values,
                                        std=features.std(ddof=0).replace(0,1).values))
    for name, table in tables.items():
        save_csv(table, folder/name)
    signature['tables_sha256'] = {name:sha(folder/name) for name in tables}
    signature['notes'] = ('Spatial transfer; dates may overlap between grids. Target SM is for evaluation '
                          'and explicitly labelled oracle diagnostics only; buffer does not establish independence.')
    save_json(signature, manifest_path)
    print(f'PREPARED: {len(ids)} grids; outputs {out}', flush=True)
    return ids, read_table(folder/'observed_sm_summary.csv').set_index('grid_id'), signature


def add_diagnostics(df):
    df = df.copy()
    sq = df.nrmse_sd**2 - (df.mean_bias / df.obs_sd)**2
    require((sq >= -1e-10*(1+df.nrmse_sd**2)).all(), 'Invalid bias/error decomposition')
    df['ubrmse'] = np.sqrt(np.maximum(0,df.rmse**2-df.mean_bias**2))
    df['ubnrmse_sd'] = np.sqrt(np.maximum(0,sq))
    df['abs_bias_sd'] = df.mean_bias.abs()/df.obs_sd
    df['bias_mse_fraction'] = (df.mean_bias**2/df.rmse.pow(2).replace(0,np.nan))
    return df


def verify_metrics(frame, obs):
    require(not frame.empty, 'Empty scores')
    require(np.isfinite(frame[['rmse','nrmse_sd','obs_sd','obs_mean','mean_bias','nse']].to_numpy(float)).all(),
            'Nonfinite essential metrics')
    require((frame.obs_sd > 0).all() and (frame.rmse >= 0).all(), 'Invalid errors or observed SD')
    require(np.allclose(frame.nrmse_sd, frame.rmse/frame.obs_sd, rtol=1e-10, atol=1e-10), 'NRMSE mismatch')
    require(np.allclose(frame.nse,1-frame.nrmse_sd**2, rtol=1e-10,atol=1e-10), 'NSE mismatch')
    for m in ('obs_mean','obs_sd','n_eval'):
        require(np.allclose(frame[m],frame.test_id.map(obs[m]),rtol=1e-10,atol=1e-10), f'Target {m} mismatch')
    require(np.allclose(frame.abs_mean_bias,frame.mean_bias.abs(),rtol=1e-10,atol=1e-10), 'Bias mismatch')
    add_diagnostics(frame)


def fit_config(rf='main', fixed=None):
    return json.dumps(dict(rf=SENSITIVITY_RF_PARAMS[rf],fixed_total=fixed),sort_keys=True,separators=(',',':'))


def metric_payload(row):
    result = {}
    for m in FIT_METRIC_COLUMNS:
        val = float(row[m])
        result[m] = (int(val) if m=='n_eval' else val) if math.isfinite(val) else None
    return result


def open_cache(out):
    db = sqlite3.connect(out/'fit_cache.sqlite3', timeout=60)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=FULL')
    db.execute('CREATE TABLE IF NOT EXISTS fits (config TEXT, target TEXT, donors TEXT, metrics TEXT, source TEXT, PRIMARY KEY(config,target,donors))')
    return db


def cache_insert(db, rows):
    with db:
        db.executemany('INSERT OR IGNORE INTO fits VALUES (?,?,?,?,?)',rows)


def payload_equal(a,b):
    return np.allclose([np.nan if a[m] is None else a[m] for m in FIT_METRIC_COLUMNS],
                       [np.nan if b[m] is None else b[m] for m in FIT_METRIC_COLUMNS],
                       equal_nan=True,rtol=1e-10,atol=1e-10)


def import_frame(db, frame, obs, ids, config, source):
    """Import scores only after the parent legacy manifest has been checked."""
    frame=frame.copy()
    if 'donor_ids' not in frame:
        frame['donor_ids']=frame['donor_id']
    verify_metrics(frame,obs)
    fixed=json.loads(config)['fixed_total']
    records={}
    allowed=set(ids)
    for r in frame.to_dict('records'):
        target, donors=r['test_id'],r['donor_ids']
        ds=donors.split(';')
        require(target in allowed and target not in ds and set(ds)<=allowed and len(ds)==len(set(ds)),
                f'Invalid imported donors: {source}')
        if 'donor_n' in r: require(int(r['donor_n'])==len(ds),f'Invalid donor count: {source}')
        if 'n_train' in r: require(int(r['n_train'])==(fixed if fixed is not None else MIN_DAYS*len(ds)),f'Invalid sample count: {source}')
        payload=metric_payload(r)
        key=(target,donors)
        if key in records: require(payload_equal(records[key],payload),f'Conflicting scores: {source}, {key}')
        records[key]=payload
    existing={(t,d):json.loads(p) for t,d,p in db.execute('SELECT target,donors,metrics FROM fits WHERE config=?',(config,))}
    for key,p in records.items():
        if key in existing: require(payload_equal(p,existing[key]),f'Conflicting cache scores: {source}, {key}')
    cache_insert(db,[(config,t,d,json.dumps(p,allow_nan=False),source) for (t,d),p in records.items()])
    print(f'REUSE: {source}: {len(records):,} verified ordered target/donor scores',flush=True)


def reuse_legacy(db,args,ids,obs,manifest):
    """Optional migration from the supplied old scripts; no writing to old output.

    Unrecognized/mismatching legacy manifests are skipped, not silently adopted.
    Individual legacy score files are checked for target/metric/sample identities.
    Legacy files remain the user's trusted local outputs; old base manifests did
    not checksum every score file. New cache is bound to the new data manifest.
    """
    old=args.reuse
    if old is None or not old.exists(): return
    try:
        m=read_json(old/'data/manifest.json')
        expected=dict(data_fingerprint=manifest['data_fingerprint'],eligible_grid_ids=ids,
                      donor_training_days=MIN_DAYS,seed=SEED,rf=RF_PARAMS,**input_versions())
        require(m.get('script_sha256') in OLD_BASE_SHA and m.get('code_version') in ('3.0','3.1'), 'Unrecognized base code')
        require(all(m.get(k)==v for k,v in expected.items()),'Data or model/library configuration mismatch')
    except (OSError, ValueError, KeyError) as e:
        print(f'REUSE SKIPPED ({old}): {e}',flush=True); return
    def adopt(path,rf='main',fixed=None,filter_fn=None):
        if not path.is_file(): return
        try:
            df=read_table(path)
            if filter_fn is not None: df=filter_fn(df)
            if not df.empty: import_frame(db,df,obs,ids,fit_config(rf,fixed),str(path.relative_to(old)))
        except (OSError,ValueError,KeyError,TypeError) as e:
            print(f'REUSE SKIPPED ({path}): {e}',flush=True)
    for f in ('single_donor/scores.csv','donor_count/scores.csv','selection/scores.csv'):
        adopt(old/f)
    # The earlier sensitivity scenarios have their own immutable manifests.
    sens=old/'robustness/sensitivity'
    for name,rf,fixed in [('buffer_50km','main',None),('rf_more_flexible','more_flexible',None),
                          ('rf_more_regularized','more_regularized',None),('fixed_total_730','main',MIN_DAYS),
                          ('cluster_250_holdout','main',None)]:
        folder=sens/name
        if not (folder/'manifest.json').exists(): continue
        try:
            s=read_json(folder/'manifest.json')
            require(s.get('main_manifest_sha256')==sha(old/'data/manifest.json') and s.get('script_sha256') in OLD_BASE_SHA,
                    'Legacy sensitivity source mismatch')
            require(s.get('rf_parameters')==SENSITIVITY_RF_PARAMS[rf] and s.get('fixed_total_samples')==fixed
                    and s.get('donor_training_days')==MIN_DAYS and s.get('seed')==SEED,
                    'Legacy sensitivity configuration mismatch')
            require(read_json(folder/'complete.json')['status']=='complete','Incomplete sensitivity')
        except (OSError,ValueError,KeyError) as e:
            print(f'REUSE SKIPPED ({folder}): {e}',flush=True); continue
        adopt(folder/'scores.csv',rf,fixed)
        if rf!='main': adopt(folder/'single_donor/scores.csv',rf)
    comp=old/'donor_composition'
    if not (comp/'manifest.json').exists(): return
    try:
        c=read_json(comp/'manifest.json')
        require(c.get('script_sha256')==OLD_COMPOSITION_SHA and c.get('base_script_sha256') in OLD_BASE_SHA,
                'Unrecognized composition code')
        require(c.get('base_data_fingerprint')==manifest['data_fingerprint'] and c.get('rf')==RF_PARAMS
                and c.get('donor_training_days')==MIN_DAYS and c.get('seed')==SEED,'Composition configuration mismatch')
        require(all(sha(old/n)==h for n,h in c['source_files_sha256'].items()),'Composition source checksum mismatch')
    except (OSError,ValueError,KeyError) as e:
        print(f'REUSE SKIPPED ({comp}): {e}',flush=True); return
    for part in ('combinations','selection'):
        adopt(comp/part/'scores.csv')
    folder=old/'donor_index_tests_v2'
    if not (folder/'manifest.json').exists(): return
    try:
        v=read_json(folder/'manifest.json')
        require(v.get('script_sha256')==OLD_INDEX_SHA and v.get('composition_code_sha256')==OLD_COMPOSITION_SHA
                and v.get('base_code_sha256') in OLD_BASE_SHA,'Unrecognized index code')
        require(v.get('data_fingerprint')==manifest['data_fingerprint'] and v.get('rf')==RF_PARAMS,
                'Index configuration mismatch')
        require(v.get('source_manifest_sha256')==sha(comp/'manifest.json') and all(
                sha(comp/sub/'scores.csv')==h for sub,h in v['source_scores'].items()),'Index source checksum mismatch')
    except (OSError,ValueError,KeyError) as e:
        print(f'REUSE SKIPPED ({folder}): {e}',flush=True); return
    for path in sorted((folder/'selection').glob('*/scores.csv')): adopt(path)


def fit_batch(task):
    root,config,groups=task
    spec=json.loads(config)
    fixed=spec['fixed_total']; rows=[]
    for donor_string,targets in groups:
        donors=donor_string.split(';')
        require(all(t not in donors for t in targets),'Target in training set')
        if fixed is None:
            X,y=train_arrays(root,donors)
        else:
            q,r=divmod(fixed,len(donors))
            require(q>=1 and q+bool(r)<=MIN_DAYS,'Invalid fixed budget')
            parts=[(training_sample(root,d),q+(i<r)) for i,d in enumerate(donors)]
            X=np.concatenate([a[0][:n] for a,n in parts]); y=np.concatenate([a[1][:n] for a,n in parts])
        rf=RandomForestRegressor(**spec['rf']); rf.fit(X,y)
        for target in targets:
            g=load_grid(root,target)
            metrics=evaluate(g['y'],rf.predict(g['X']),g['months'])
            rows.append((config,target,donor_string,json.dumps(metric_payload(metrics),allow_nan=False),'new_rf_fit'))
    return rows


def run_plan(db, plan, args, obs, config, label):
    """Fit each exact ordered donor set once per pending batch, across targets."""
    require(not plan.empty, f'Empty plan: {label}')
    wanted=set(plan[['test_id','donor_ids']].itertuples(index=False,name=None))
    done=set(db.execute('SELECT target,donors FROM fits WHERE config=?',(config,)))
    groups=defaultdict(set)
    for t,d in wanted-done: groups[d].add(t)
    groups=[(d,sorted(ts)) for d,ts in sorted(groups.items())]
    batches=[(str(args.root),config,groups[i:i+args.batch_size]) for i in range(0,len(groups),args.batch_size)]
    print(f'{label}: {len(plan):,} plan rows; {len(wanted-done):,} pending evaluations; {len(groups):,} forests',flush=True)
    if batches:
        completed=0
        def accept(rows):
            nonlocal completed
            cache_insert(db,rows); completed+=1
            if completed==1 or completed%20==0 or completed==len(batches):
                print(f'{label}: {completed}/{len(batches)} checkpoint batches',flush=True)
        if args.jobs==1:
            for task in batches: accept(fit_batch(task))
        else:
            tasks=iter(batches)
            with ProcessPoolExecutor(max_workers=args.jobs) as executor:
                pending={executor.submit(fit_batch,next(tasks)) for _ in range(min(2*args.jobs,len(batches)))}
                while pending:
                    ready,pending=wait(pending,return_when=FIRST_COMPLETED)
                    for future in ready:
                        accept(future.result())
                        task=next(tasks,None)
                        if task is not None: pending.add(executor.submit(fit_batch,task))
    records=[dict(test_id=t,donor_ids=d,**json.loads(p),fit_source=s)
             for t,d,p,s in db.execute('SELECT target,donors,metrics,source FROM fits WHERE config=?',(config,))
             if (t,d) in wanted]
    require(len(records)==len(wanted),f'Incomplete cache: {label}')
    df=plan.merge(pd.DataFrame(records),on=['test_id','donor_ids'],validate='many_to_one')
    require(len(df)==len(plan),'Incomplete score join')
    for m in FIT_METRIC_COLUMNS: df[m]=pd.to_numeric(df[m],errors='raise')
    verify_metrics(df,obs)
    return add_diagnostics(df)


def pair_summary(paired, keys):
    rows=[]
    for group,part in paired.groupby(keys,sort=True):
        if not isinstance(group,tuple): group=(group,)
        row=dict(zip(keys,group)); row['n_targets']=part.test_id.nunique()
        for m in METRICS:
            d=part['delta_'+m].dropna(); good=d.gt(0) if m=='anomaly_r' else d.lt(0)
            bad=d.lt(0) if m=='anomaly_r' else d.gt(0)
            row.update({f'median_delta_{m}':d.median(),f'q25_delta_{m}':d.quantile(.25),f'q75_delta_{m}':d.quantile(.75),
                        f'improved_n_{m}':int(good.sum()),f'worsened_n_{m}':int(bad.sum()),f'equal_n_{m}':int(d.eq(0).sum()),
                        f'valid_n_{m}':len(d),f'improved_pct_{m}':100*good.mean() if len(d) else np.nan})
        rows.append(row)
    return pd.DataFrame(rows)


def common_args(parser):
    parser.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--reuse',type=Path,default=None,help='Separate legacy results directory (default: sibling results_final if distinct from --out)')
    parser.add_argument('--no-reuse',action='store_true',help='Do not import old results; new cache still resumes')
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--batch-size',type=int,default=8)


def resolve_args(args):
    args.root=args.root.expanduser().resolve(); args.out=args.out.expanduser().resolve()
    if args.no_reuse:
        args.reuse=None
    elif args.reuse is not None:
        args.reuse=args.reuse.expanduser().resolve()
    else:
        legacy=(args.out.parent/'results_final').resolve()
        args.reuse=None if legacy==args.out else legacy
    require(args.root.is_dir(),f'Dataset not found: {args.root}')
    require(args.jobs>=1 and args.batch_size>=1,'jobs and batch size must be positive')
    require(args.out!=args.root and args.root not in args.out.parents and args.out not in args.root.parents,
            'Output must be separate from source data')
    if args.reuse is not None:
        require(args.out!=args.reuse and args.out not in args.reuse.parents and args.reuse not in args.out.parents,
                'New output must be separate from old results')
    return args

# -----------------------------------------------------------------------------
# Fig. 1–3 experiments. Each sensitivity changes one condition only.
# -----------------------------------------------------------------------------
DISTANCE_SCENARIOS={
    'main':dict(buffer=100.,rf='main',fixed=None,cluster=False,single=True),
    'buffer50':dict(buffer=50.,rf='main',fixed=None,cluster=False,single=False),
    'rf_flexible':dict(buffer=100.,rf='more_flexible',fixed=None,cluster=False,single=True),
    'rf_regularized':dict(buffer=100.,rf='more_regularized',fixed=None,cluster=False,single=True),
    'fixed730':dict(buffer=100.,rf='main',fixed=MIN_DAYS,cluster=False,single=False),
    'cluster250':dict(buffer=100.,rf='main',fixed=None,cluster=True,single=False),
}


def single_plan(ids):
    return pd.DataFrame([dict(test_id=t,donor_id=d,donor_ids=d,donor_n=1,n_train=MIN_DAYS,
                              distance_km=haversine(t,d),passes_100km_buffer=int(haversine(t,d)>100))
                         for t in ids for d in ids if t!=d])


def write_single(df,folder):
    df=df.sort_values(['test_id','distance_km','donor_id'])
    save_csv(df,folder/'scores.csv')
    within=[]; pooled=[]
    for m in METRICS:
        rho,n=safe_rho(df.distance_km,df[m]); pooled.append(dict(subset='all_pairs',predictor='distance_km',metric=m,spearman_rho=rho,n_pairs=n))
        for t,part in df.groupby('test_id'):
            rho,n=safe_rho(part.distance_km,part[m]); within.append(dict(subset='all_pairs',test_id=t,predictor='distance_km',metric=m,spearman_rho=rho,n_pairs=n))
    within=pd.DataFrame(within); summary=rho_summary(within,['subset','predictor','metric'])
    save_csv(within,folder/'target_correlations.csv'); save_csv(pd.DataFrame(pooled),folder/'pooled_correlations.csv')
    save_csv(summary,folder/'correlation_summary.csv')
    print('FIG 2:\n'+summary.to_string(index=False),flush=True)


def count_plan(ids,scenario):
    rows=[]; skipped=[]; labels=clusters(ids,250)[0] if scenario['cluster'] else None
    for t in ids:
        pool=ids if labels is None else [g for g in ids if labels[g]!=labels[t]]
        ranked=nearest(t,pool,scenario['buffer'])
        if len(ranked)<MAX_K:
            require(labels is not None,f'Fewer than {MAX_K} eligible donors: {t}')
            skipped.append(dict(test_id=t,n_eligible=len(ranked),reason='fewer than 10 donors')); continue
        for k in range(1,MAX_K+1):
            ds=[d for d,_ in ranked[:k]]; km=[dist for _,dist in ranked[:k]]
            rows.append(dict(test_id=t,strategy='GeoNear',donor_n=k,donor_ids=';'.join(ds),
                             n_train=scenario['fixed'] if scenario['fixed'] is not None else MIN_DAYS*k,
                             mean_donor_distance_km=float(np.mean(km)),max_donor_distance_km=max(km),buffer_km=scenario['buffer'],n_eligible=len(ranked)))
    return pd.DataFrame(rows),pd.DataFrame(skipped,columns=['test_id','n_eligible','reason'])


def write_count(df,folder):
    df=df.sort_values(['test_id','donor_n']).copy()
    save_csv(df,folder/'scores.csv')
    summary=metric_summary(df,['donor_n'])
    summary['nrmse_below_one_n']=df.groupby('donor_n').nrmse_sd.apply(lambda x:int(x.lt(1).sum())).values
    summary['nubrmse_below_one_n']=df.groupby('donor_n').ubnrmse_sd.apply(lambda x:int(x.lt(1).sum())).values
    summary['median_bias_mse_fraction']=df.groupby('donor_n').bias_mse_fraction.median().values
    save_csv(summary,folder/'summary.csv')
    for m in METRICS: df['delta_'+m]=df.groupby('test_id')[m].diff()
    steps=df[df.donor_n.gt(1)].copy()
    save_csv(steps,folder/'incremental_scores.csv'); save_csv(pair_summary(steps,['donor_n']),folder/'incremental_summary.csv')
    print('FIG 3:\n'+summary[['donor_n','n_targets']+['median_'+m for m in METRICS]].to_string(index=False),flush=True)


def run_distance(args,ids,obs,db,name):
    s=DISTANCE_SCENARIOS[name]; folder=args.out/'donor_distance'/name
    cfg=fit_config(s['rf'],s['fixed'])
    if s['single'] and args.stage in ('all','single'):
        plan=single_plan(ids)
        scores=run_plan(db,plan,args,obs,fit_config(s['rf']),f'{name} / Fig 2')
        require(len(scores)==len(ids)*(len(ids)-1),'Incomplete Fig 2')
        write_single(scores,folder/'single_donor')
    if args.stage in ('all','count'):
        plan,skipped=count_plan(ids,s)
        save_csv(skipped,folder/'donor_count'/'skipped_targets.csv')
        if plan.empty:
            print(f'{name}: no eligible targets'); return
        save_csv(plan,folder/'donor_count'/'plan.csv')
        scores=run_plan(db,plan,args,obs,cfg,f'{name} / Fig 3')
        write_count(scores,folder/'donor_count')
        if s['cluster']:
            p=args.out/'donor_distance/main/donor_count/scores.csv'
            if p.exists():
                main=read_table(p); write_count(main[main.test_id.isin(scores.test_id)],folder/'matched_main_100km')
    save_json(dict(scenario=name,**s,stage=args.stage),folder/'configuration.json')


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage',nargs='?',default='all',choices=['all','prepare','single','count'])
    common_args(p)
    g=p.add_mutually_exclusive_group(); g.add_argument('--sensitivity',action='store_true'); g.add_argument('--scenario',choices=DISTANCE_SCENARIOS)
    args=resolve_args(p.parse_args()); ids,obs,m=prepare_inputs(args)
    if args.stage=='prepare': return
    scenarios=list(DISTANCE_SCENARIOS) if args.sensitivity else [args.scenario or 'main']
    db=open_cache(args.out)
    try:
        reuse_legacy(db,args,ids,obs,m)
        for name in scenarios: run_distance(args,ids,obs,db,name)
    finally: db.close()
    print('DONE:',args.out/'donor_distance',flush=True)

if __name__=='__main__':
    main()
