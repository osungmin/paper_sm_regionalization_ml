#!/usr/bin/env python3
"""Standalone HGB donor selection and Fig. S6 for SoMoBench Asia.

    uv run python donor_index_hgb_standalone.py selection --jobs 4 --plot
    uv run python donor_index_hgb_standalone.py plot --metric anomaly_r

Requires numpy, pandas, scipy, scikit-learn and threadpoolctl. Plotting
also uses matplotlib. No other study scripts or previous results required.
Use --root for the SoMoBench folder, --out for a separate HGB run folder.
The plot stage reads saved HGB results and does not require input data.

The default is selection (35 targets, 11 strategies, 3 donors, >100 km).
The correlations stage samples 100 donor groups per target. The all stage
runs correlations and selection. Target observations enter evaluation and
the exploratory soil-moisture diagnostics, never the model training.
"""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import random
import math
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
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

DEFAULT_ROOT = Path("/Volumes/SSD_O/somobench/SoMoBench_v1.0")
DEFAULT_OUT = Path(__file__).resolve().parent / "results_hgb_standalone"
CODE_VERSION = "4.0-hgb-standalone.1"
MODEL_NAME = "HistGradientBoostingRegressor"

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
SEED = 42
MIN_DAYS = 730

# Fixed a priori for all targets and strategies. No target-specific tuning.
# All sampled training rows are used, with no internal validation split.
HGB_PARAMS = dict(
    loss="squared_error",
    learning_rate=0.1,
    max_iter=100,
    max_leaf_nodes=31,
    max_depth=None,
    min_samples_leaf=20,
    l2_regularization=0.0,
    max_bins=255,
    early_stopping=False,
    random_state=SEED,
)

METRICS = ("nrmse_sd", "ubnrmse_sd", "anomaly_r")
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


def _fit_donors(root, donors, params):
    """Fit only on donor samples, preserving the exact order of the original plan."""
    if not donors or len(set(donors)) != len(donors):
        raise ValueError(f"Empty or repeated donors: {donors}")
    X, y = train_arrays(root, donors)
    return HistGradientBoostingRegressor(**params).fit(X, y)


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
# Input preparation and cache for the standalone HGB experiments.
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
                     model=MODEL_NAME, hgb_parameters=HGB_PARAMS,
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
    tables = {
        'eligible_grids.csv': meta.loc[ids].reset_index(),
        'climate_features.csv': climate,
        'predictor_descriptors.csv': meteo,
        'observed_sm_summary.csv': obs,
    }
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


def fit_config():
    return json.dumps(
        dict(model=MODEL_NAME, hgb_parameters=HGB_PARAMS),
        sort_keys=True, separators=(",", ":")
    )


def metric_payload(row):
    result = {}
    for m in FIT_METRIC_COLUMNS:
        val = float(row[m])
        result[m] = (int(val) if m=='n_eval' else val) if math.isfinite(val) else None
    return result


def open_cache(out):
    db = sqlite3.connect(out/'hgb_fit_cache.sqlite3', timeout=60)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=FULL')
    db.execute('CREATE TABLE IF NOT EXISTS fits (config TEXT, target TEXT, donors TEXT, metrics TEXT, source TEXT, PRIMARY KEY(config,target,donors))')
    return db


def cache_insert(db, rows):
    with db:
        db.executemany('INSERT OR IGNORE INTO fits VALUES (?,?,?,?,?)',rows)


def fit_batch(task):
    root, config, groups = task
    spec = json.loads(config)
    require(spec["model"] == MODEL_NAME, "Unexpected estimator in HGB cache key")
    rows = []
    # One native thread per worker so --jobs controls the actual parallelism.
    with threadpool_limits(limits=1):
        for donor_string, targets in groups:
            donors = donor_string.split(";")
            require(all(t not in donors for t in targets), "Target in training set")
            model = _fit_donors(root, donors, spec["hgb_parameters"])
            for target in targets:
                g = load_grid(root, target)
                metrics = evaluate(g["y"], model.predict(g["X"]), g["months"])
                payload = json.dumps(metric_payload(metrics), allow_nan=False)
                rows.append((config, target, donor_string, payload, "new_hgb_fit"))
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
    print(f'{label}: {len(plan):,} plan rows; {len(wanted-done):,} pending evaluations; {len(groups):,} HGB models',flush=True)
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
    df['model'] = MODEL_NAME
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
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT, help='SoMoBench data directory')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT, help='Results directory for fitting or plotting')
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--batch-size',type=int,default=8)


def resolve_args(args):
    args.root=args.root.expanduser().resolve(); args.out=args.out.expanduser().resolve()
    require(args.root.is_dir(),f'Dataset not found: {args.root}')
    require(args.jobs>=1 and args.batch_size>=1,'jobs and batch size must be positive')
    require(args.out!=args.root and args.root not in args.out.parents and args.out not in args.root.parents,
            'Output must be separate from source data')
    return args


# Donor selection and correlations
MAX_COMBINATIONS=100
KEYS=['test_id','strategy','donor_n']
REDUCED_COLS=tuple(f'{stat}_{var}_lag1' for var in MET for stat in ('mean','sd'))
# Dict insertion order is the reporting order. The main six are fixed.
MAIN_INDICES={
    'geographic':('mean_donor_distance_km','Geographic distance','GeoNear',None),
    'climate_combined':('mean_climate_distance','Climatic combined (5)','ClimateNear','GeoClimate'),
    'meteo_reduced':('mean_meteorological_reduced_distance','Meteorological combined (8)','MeteoReducedNear','GeoMeteoReduced'),
    'climate_log_precip':('mean_climate_log_precip_dissimilarity','Log precipitation','LogPrecipNear','GeoLogPrecip'),
    'climate_log_aridity':('mean_climate_log_aridity_dissimilarity','Log aridity','AridityNear','GeoAridity'),
    'soil_moisture':('mean_sm_dissimilarity','Mean soil moisture (oracle)','SMNear','GeoSM'),
}
INDEX_SCENARIOS={
    'main':dict(buffer=100.,k=3),
    'buffer50':dict(buffer=50.,k=3),
    'k5':dict(buffer=100.,k=5),
}


def standardized_table(out,filename,scaling_filename,ids):
    raw=read_table(out/'data'/filename).set_index('grid_id').loc[ids]
    scaling=read_table(out/'data'/scaling_filename).set_index('feature')
    z=(raw[scaling.index.tolist()]-scaling['mean'])/scaling['std'].replace(0,1)
    require(np.isfinite(z.to_numpy(float)).all(),f'Invalid standardized data: {filename}')
    return raw,z


def load_descriptors(out,ids,obs,all_indices=False):
    """Build the exact original descriptors plus the agreed eight-column metric."""
    climate_raw,climate=standardized_table(out,'climate_features.csv','climate_scaling.csv',ids)
    meteo_raw,meteo=standardized_table(out,'predictor_descriptors.csv','predictor_scaling.csv',ids)
    require(len(climate.columns)==5 and len(meteo.columns)==20,'Unexpected descriptor schema')
    reduced=meteo[list(REDUCED_COLS)]
    sm=obs.loc[ids,'obs_mean']
    definitions=dict(MAIN_INDICES)
    if all_indices:
        definitions['meteo_full']=('mean_meteorological_distance','Meteorological combined (20)','MeteoNear','GeoMeteo')
        definitions['precip_mean']=('mean_precip_mean_dissimilarity','Mean precipitation (raw)','PrecipNear','GeoPrecip')
        for c in CLIMATE:
            index='climate_'+c
            if index not in definitions:
                definitions[index]=('mean_'+index+'_dissimilarity',c,'Near_'+index,'Geo_'+index)
        for c in meteo_raw.columns:
            index='meteo_'+c
            definitions[index]=('mean_'+index+'_dissimilarity',c,'Near_'+index,'Geo_'+index)
    scalar={**{'climate_'+c:climate_raw[c] for c in CLIMATE},
            **{'meteo_'+c:meteo_raw[c] for c in meteo_raw.columns},
            'precip_mean':np.expm1(climate_raw['log_precip']), 'soil_moisture':sm}
    require(all(np.isfinite(x.to_numpy(float)).all() for x in scalar.values()),'Nonfinite scalar descriptors')
    require(scalar['precip_mean'].ge(0).all(),'Negative reconstructed precipitation')
    # Pair tables retain the original implementation's exact norm and tie-break
    # operations. Only the reduced metric uses its original pandas sum-of-squares.
    pair={}
    for t in ids:
        reduced_diff=np.sqrt(((reduced-reduced.loc[t])**2).sum(axis=1))
        for d in ids:
            if t==d: continue
            values={}
            for index in definitions:
                if index=='geographic': v=haversine(t,d)
                elif index=='climate_combined': v=np.linalg.norm(climate.loc[t].to_numpy()-climate.loc[d].to_numpy())
                elif index=='meteo_reduced': v=reduced_diff.loc[d]
                elif index=='meteo_full': v=np.linalg.norm(meteo.loc[t].to_numpy()-meteo.loc[d].to_numpy())
                else: v=abs(scalar[index].loc[t]-scalar[index].loc[d])
                values[index]=float(v)
            pair[t,d]=values
    return definitions,pair


def index_table(definitions):
    rows=[]
    for index,(column,label,near,geo) in definitions.items():
        rows.append(dict(index=index,predictor=column,label=label,unconstrained_strategy=near,
                         constrained_strategy=geo,main_index=index in MAIN_INDICES,
                         oracle_index=index=='soil_moisture'))
    return pd.DataFrame(rows)


def describe_set(t,donors,definitions,pair):
    return {spec[0]:float(np.mean([pair[t,d][index] for d in donors]))
            for index,spec in definitions.items()}


def unrank_combination(pool,k,rank):
    """Zero-based lexicographic rank -> combination, without full enumeration."""
    n=len(pool); require(0<=rank<math.comb(n,k),'Invalid combination rank')
    result=[]; start=0
    for left in range(k,0,-1):
        for j in range(start,n-left+1):
            block=math.comb(n-j-1,left-1)
            if rank<block:
                result.append(pool[j]); start=j+1; break
            rank-=block
    return tuple(result)


def sample_combinations(pool,k,cap,target):
    # Exact same seed/key and rank algorithm as donor_composition.py v1.0.
    # Therefore main and k5 reproduce the previous 100-combination samples.
    pool=tuple(sorted(pool)); total=math.comb(len(pool),k)
    if total<=cap: return total,list(enumerate(itertools.combinations(pool,k)))
    rng=random.Random(seed_for(SEED,'donor_composition_v1',target,k))
    ranks=sorted(rng.sample(range(total),cap))
    return total,[(r,unrank_combination(pool,k,r)) for r in ranks]


def eligible_rank(t,ids,scenario):
    geo=[d for d,_ in nearest(t,ids,scenario['buffer'])]
    require(len(geo)>=max(CANDIDATE_N,scenario['k']),f'Insufficient eligible donors: {t}')
    return geo


def combination_plan(ids,definitions,pair,scenario,cap):
    rows=[]; inventory=[]; k=scenario['k']
    for t in ids:
        geo=eligible_rank(t,ids,scenario)
        total,sampled=sample_combinations(geo,k,cap,t)
        inventory.append(dict(test_id=t,donor_n=k,n_eligible=len(geo),n_possible=total,n_sampled=len(sampled),
                              sampling='exhaustive' if total<=cap else 'uniform_without_replacement'))
        for i,(rank,ds) in enumerate(sampled,1):
            rows.append(dict(test_id=t,donor_n=k,combination_id=i,combination_rank=rank,donor_ids=';'.join(ds),
                             n_eligible=len(geo),n_possible=total,n_train=MIN_DAYS*k,buffer_km=scenario['buffer'],
                             oracle_target_sm_used=False,max_donor_distance_km=max(pair[t,d]['geographic'] for d in ds),
                             **describe_set(t,ds,definitions,pair)))
    plan=pd.DataFrame(rows); inventory=pd.DataFrame(inventory)
    require(not plan.duplicated(['test_id','donor_n','donor_ids']).any(),'Duplicate combination')
    require(len(plan)==int(inventory.n_sampled.sum()),'Incorrect combination count')
    return plan,inventory


def selection_plan(ids,definitions,pair,scenario):
    rows=[]; k=scenario['k']
    for t in ids:
        geo=eligible_rank(t,ids,scenario)
        for index,spec in definitions.items():
            for constrained in ((False,) if index=='geographic' else (False,True)):
                strategy=spec[3] if constrained else spec[2]
                pool=geo[:CANDIDATE_N] if constrained else geo
                # Geographic baseline keeps the exact distance order. All other
                # strategies rank by the selected descriptor, ties by grid ID.
                donors=pool[:k] if index=='geographic' else sorted(pool,key=lambda d:(pair[t,d][index],d))[:k]
                rows.append(dict(test_id=t,strategy=strategy,donor_n=k,donor_ids=';'.join(donors),
                                 selection_index=index,n_eligible=len(geo),candidate_n=len(pool),
                                 geographically_constrained=constrained,n_train=MIN_DAYS*k,buffer_km=scenario['buffer'],
                                 analysis_scope='oracle' if index=='soil_moisture' else ('main' if index in MAIN_INDICES else 'exploratory'),
                                 oracle_target_sm_used=index=='soil_moisture',main_index=index in MAIN_INDICES,
                                 mean_index_dissimilarity=float(np.mean([pair[t,d][index] for d in donors])),
                                 max_donor_distance_km=max(pair[t,d]['geographic'] for d in donors),
                                 **describe_set(t,donors,definitions,pair)))
    plan=pd.DataFrame(rows)
    require(not plan.duplicated(KEYS).any() and len(plan)==len(ids)*(2*len(definitions)-1),'Incomplete selection plan')
    return plan


def validate_plan(plan,ids,scenario,selection=False):
    pools={t:eligible_rank(t,ids,scenario) for t in ids}
    k=scenario['k']
    for row in plan.itertuples(index=False):
        donors=row.donor_ids.split(';'); pool=pools[row.test_id]
        if selection and row.geographically_constrained: pool=pool[:CANDIDATE_N]
        require(len(donors)==k==row.donor_n==len(set(donors)) and set(donors)<=set(pool),
                     f'Invalid donor list: {row.test_id}/{row.donor_ids}')
        require(row.n_train==MIN_DAYS*k,'Incorrect training count')
        if selection:
            require(row.oracle_target_sm_used==(row.selection_index=='soil_moisture'),'Oracle flag mismatch')
        else:
            require(donors==sorted(donors) and not row.oracle_target_sm_used,'Invalid random set order/flag')


def write_combinations(scores,definitions,folder):
    scores=scores.sort_values(['test_id','donor_n','combination_id'])
    save_csv(scores,folder/'scores.csv')
    predictors=[spec[0] for spec in definitions.values()]
    rows=[]
    for (target,k),part in scores.groupby(['test_id','donor_n'],sort=True):
        for predictor in predictors:
            for response in METRICS:
                rho,n=safe_rho(part[predictor],part[response])
                rows.append(dict(test_id=target,donor_n=k,predictor=predictor,response=response,
                                 spearman_rho=rho,n_combinations=len(part),n_valid=n,n_eligible=int(part.n_eligible.iloc[0])))
    corr=pd.DataFrame(rows)
    summary=rho_summary(corr,['donor_n','predictor','response'])
    save_csv(corr,folder/'target_correlations.csv')
    save_csv(summary,folder/'correlation_summary.csv')
    save_csv(metric_summary(scores,['test_id','donor_n']),folder/'target_performance_summary.csv')
    shown=summary.pivot(index='predictor',columns='response',values='median_rho').reindex(predictors)[list(METRICS)]
    print('\nFIG 4: median within-target Spearman rho\n'+shown.to_string(float_format=lambda x:f'{x:+.3f}'),flush=True)


def write_selection(scores,definitions,folder):
    scores=scores.sort_values(KEYS)
    save_csv(scores,folder/'scores.csv')
    save_csv(scores[~scores.oracle_target_sm_used],folder/'operational_scores.csv')
    save_csv(scores[scores.oracle_target_sm_used],folder/'oracle_scores.csv')
    summary=metric_summary(scores,['analysis_scope','strategy','donor_n'])
    save_csv(summary,folder/'strategy_summary.csv')
    keys=['test_id','donor_n']
    ref=scores[scores.strategy.eq('GeoNear')][keys+list(METRICS)].rename(columns={m:'geo_'+m for m in METRICS})
    paired=scores[~scores.strategy.eq('GeoNear')].merge(ref,on=keys,validate='many_to_one')
    require(len(paired)==len(scores)-len(ref),'Missing matched GeoNear baseline')
    for m in METRICS: paired['delta_'+m]=paired[m]-paired['geo_'+m]
    save_csv(paired,folder/'paired_comparison.csv')
    comparison=pair_summary(paired,['analysis_scope','strategy','donor_n'])
    save_csv(comparison,folder/'paired_summary.csv')
    # Paired effect of the geographic constraint itself: constrained minus
    # unrestricted, same descriptor, same target, same k and HGB configuration.
    parts=[]
    for index,spec in definitions.items():
        if index=='geographic': continue
        near,geo=spec[2],spec[3]
        other=scores[scores.strategy.eq(near)][keys+['donor_ids']+list(METRICS)].rename(
              columns={c:'unrestricted_'+c for c in ['donor_ids']+list(METRICS)})
        left=scores[scores.strategy.eq(geo)]
        part=left.merge(other,on=keys,validate='one_to_one')
        require(len(part)==len(left)==len(other),'Missing geographic constraint comparison')
        part['unrestricted_strategy']=near
        for m in METRICS: part['delta_'+m]=part[m]-part['unrestricted_'+m]
        parts.append(part)
    constraints=pd.concat(parts,ignore_index=True)
    save_csv(constraints,folder/'geographic_constraint_paired.csv')
    save_csv(pair_summary(constraints,['strategy','unrestricted_strategy','donor_n']),folder/'geographic_constraint_summary.csv')
    print('\nHGB selection: absolute median performance\n'+summary[['strategy']+['median_'+m for m in METRICS]].to_string(index=False,float_format=lambda x:f'{x:.3f}'),flush=True)
    print('\nHGB selection: median paired differences and improvement frequencies vs GeoNear\n'+comparison[['strategy']+[f'median_delta_{m}' for m in METRICS]+[f'improved_pct_{m}' for m in METRICS]].to_string(index=False,float_format=lambda x:f'{x:.3f}'),flush=True)


def run_scenario(args,ids,obs,db,definitions,pair,name):
    s=INDEX_SCENARIOS[name]
    mode='all_indices' if args.all_indices else 'main_indices'
    folder=args.out/'donor_index'/name/mode
    combo_folder=folder/'combinations'
    if args.max_combinations!=MAX_COMBINATIONS:
        combo_folder=folder/f'combinations_cap{args.max_combinations}'
    save_csv(index_table(definitions),folder/'index_names.csv')
    config=fit_config()
    common=dict(version=CODE_VERSION,scenario=name,**s,scope=mode,metrics=list(METRICS),
                indices=list(definitions),candidate_n=CANDIDATE_N,donor_training_days=MIN_DAYS,
                seed=SEED,script_sha256=sha(__file__),data_manifest_sha256=sha(args.out/'data/manifest.json'),
                model=MODEL_NAME,hgb_parameters=HGB_PARAMS)
    # Immutable scenario manifests prevent accidental mixing after code changes.
    def manifest(dest,extra):
        expected={**common,**extra}; path=dest/'manifest.json'
        if path.exists(): require(read_json(path)==expected,f'Scenario configuration changed: {path}; use a new --out')
        else: save_json(expected,path)
    if args.stage in ('all','correlations','plan'):
        manifest(combo_folder,dict(max_combinations=args.max_combinations,random_fit_order='sorted grid IDs'))
        plan,inventory=combination_plan(ids,definitions,pair,s,args.max_combinations)
        validate_plan(plan,ids,s)
        save_csv(plan,combo_folder/'plan.csv'); save_csv(inventory,combo_folder/'sampling_summary.csv')
        print(f'{name}: {len(plan):,} Fig 4 combinations',flush=True)
        if args.stage!='plan':
            scores=run_plan(db,plan,args,obs,config,f'{name} / Fig 4')
            write_combinations(scores,definitions,combo_folder)
            save_json(dict(status='complete',n_results=len(scores),n_targets=int(scores.test_id.nunique())),combo_folder/'complete.json')
    if args.stage in ('all','selection','plan'):
        dest=folder/'selection'
        manifest(dest,dict(strategy_fit_order='descriptor rank; grid-ID tie break'))
        plan=selection_plan(ids,definitions,pair,s)
        validate_plan(plan,ids,s,selection=True)
        save_csv(plan,dest/'plan.csv')
        print(f'{name}: {len(plan):,} HGB selection evaluations',flush=True)
        if args.stage!='plan':
            scores=run_plan(db,plan,args,obs,config,f'{name} / HGB selection')
            write_selection(scores,definitions,dest)
            save_json(dict(status='complete',n_results=len(scores),n_targets=int(scores.test_id.nunique())),dest/'complete.json')


# Plotting is optional. Import matplotlib only in the parent process.
def plot_selection(results, scenario, all_indices, metric):
    """Draw HGB-versus-HGB GeoNear differences using the Fig. 5 styling."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    STRATEGIES = ['LogPrecipNear','GeoLogPrecip','AridityNear','GeoAridity','ClimateNear','GeoClimate','MeteoReducedNear','GeoMeteoReduced','SMNear','GeoSM']
    LABELS = ['Precip\nNear','Geo\nPrecip','Aridity\nNear','Geo\nAridity','Climate\nNear','Geo\nClimate','Meteo\nNear','Geo\nMeteo','SM\nNear','Geo\nSM']
    COLORS = ['#91B9D5']*4 + ['#427DA8']*4 + ['#C88C56']*2
    # Figure settings (standalone)
    FIG_WIDTH, FIG_HEIGHT = 12.5, 4.8
    DPI = 600
    FONT_FAMILY = 'DejaVu Sans'
    FONT_SIZE, TITLE_SIZE, AXIS_LABEL_SIZE = 12, 14, 13
    TICK_SIZE, LEGEND_SIZE, ANNOTATION_SIZE = 12, 12, 12
    X_TICK_SIZE = 8  # Ten categories per panel; adjust if needed.
    BAR_LABEL_SIZE = 9
    TITLE_X = (0.0, 0.0)
    TITLE_Y = (1.0, 1.0)
    TITLE_PAD = (12, 12)
    X_TICK_PAD = 3
    Y_LABEL_PAD = 4
    Y_LIMITS = (None, (0, 108))
    Y_TICKS = (None, np.arange(0, 101, 20))
    plt.rcParams.update({'font.family': FONT_FAMILY, 'font.size': FONT_SIZE,
                         'axes.titlesize': TITLE_SIZE, 'axes.labelsize': AXIS_LABEL_SIZE,
                         'xtick.labelsize': TICK_SIZE, 'ytick.labelsize': TICK_SIZE,
                         'legend.fontsize': LEGEND_SIZE, 'savefig.dpi': DPI,
                         'axes.spines.top': False, 'axes.spines.right': False})

    out=results/'figures'
    source=results/'donor_index'/scenario/('all_indices' if all_indices else 'main_indices')/'selection'
    if not (source/'complete.json').is_file():
        raise FileNotFoundError(f"Run donor_index_hgb_standalone.py selection for this scenario first: {source}")
    complete=json.loads((source/'complete.json').read_text(encoding='utf-8'))
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    if complete['status'] != 'complete' or complete['n_targets'] != 35:
        raise ValueError("Incomplete HGB selection results")
    if manifest.get('model') != 'HistGradientBoostingRegressor' or manifest['scenario'] != scenario:
        raise ValueError("Expected HGB results for the selected scenario")
    df=pd.read_csv(source/'paired_comparison.csv',dtype={'test_id':str})
    if 'model' not in df or not df.model.eq('HistGradientBoostingRegressor').all():
        raise ValueError("Expected only HGB scores in paired_comparison.csv")
    k=5 if scenario=='k5' else 3
    df=df[df.donor_n.eq(k)&df.strategy.isin(STRATEGIES)].copy()
    if df.test_id.isna().any(): raise ValueError('Missing target IDs')
    ids=sorted(df.test_id.unique())
    if len(ids)!=35 or df.duplicated(['test_id','strategy']).any() or set(zip(df.test_id,df.strategy))!={(t,s) for t in ids for s in STRATEGIES}:
        raise ValueError('Expected 35 targets for each of the ten alternative strategies')
    col='delta_'+metric; higher=metric=='anomaly_r'
    for field in (col, metric, 'geo_'+metric):
        df[field] = pd.to_numeric(df[field], errors='raise')
        if np.isinf(df[field]).any(): raise ValueError(f'Infinite values in {field}')
    if df.groupby('test_id')['geo_'+metric].nunique(dropna=False).gt(1).any():
        raise ValueError('Inconsistent GeoNear baseline within target')
    if not np.allclose(df[col],df[metric]-df['geo_'+metric],equal_nan=True): raise ValueError('Paired differences do not match GeoNear')
    name={'nrmse_sd':'nRMSE','ubnrmse_sd':'nubRMSE','anomaly_r':'Anomaly correlation'}[metric]
    vals=[df[df.strategy.eq(s)].set_index('test_id').reindex(ids)[col].to_numpy(float) for s in STRATEGIES]
    valid=[v[np.isfinite(v)] for v in vals]
    if any(len(v)==0 for v in valid): raise ValueError('No valid paired differences')
    counts=[int(np.sum(v>0 if higher else v<0)) for v in valid]; pct=[100*n/len(v) for n,v in zip(counts,valid)]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(FIG_WIDTH,FIG_HEIGHT))
    pos=np.arange(1,11)
    bp=ax.boxplot(valid,positions=pos,widths=.55,patch_artist=True,showfliers=False,whis=(5,95),medianprops={'color':'#222222','linewidth':2},boxprops={'edgecolor':'#555555'},whiskerprops={'color':'#777777'},capprops={'color':'#777777'})
    rng=np.random.default_rng(42)
    for i,(x,v,c,patch) in enumerate(zip(pos,vals,COLORS,bp['boxes'])):
        patch.set_facecolor(c); patch.set_alpha(.23)
        if i%2: patch.set_hatch('//')
        jitter=rng.uniform(-.16,.16,len(v)); ok=np.isfinite(v)
        ax.scatter(x+jitter[ok],v[ok],s=18,c=c,alpha=.8,edgecolors='white',linewidths=.35,zorder=3)
    ax.axhline(0,color='#777777',ls='--',lw=1)
    ax.set_ylabel(
        rf"$\mathrm{{{name.replace(' ', '~')}}}_{{\mathrm{{strategy}}}}"
        rf"-\mathrm{{{name.replace(' ', '~')}}}_{{\mathrm{{GeoNear}}}}$"
    )

    ax.set_title(f'(a) Differences in {name}',
                 loc='left', fontweight='bold',
                 x=TITLE_X[0], y=TITLE_Y[0], pad=TITLE_PAD[0])
    bars=bx.bar(pos,pct,color=COLORS,width=.65,edgecolor='#666666',linewidth=.5)
    for i,(bar,n,v,y) in enumerate(zip(bars,counts,valid,pct)):
        if i%2: bar.set_hatch('//')
        bx.text(bar.get_x()+bar.get_width()/2,y+2,f'{n}/{len(v)}',ha='center',fontsize=BAR_LABEL_SIZE)
    bx.axhline(50,color='#777777',ls='--',lw=1)
    bx.set_ylabel('Targets improved (%)'); bx.set_title('(b) Improvement frequency',loc='left',fontweight='bold',x=TITLE_X[1],y=TITLE_Y[1],pad=TITLE_PAD[1])
    for axis in (ax,bx):
        axis.set_xticks(pos,LABELS); axis.set_xlim(.4,10.6)
        axis.tick_params(axis='x',pad=X_TICK_PAD,labelsize=X_TICK_SIZE)
        axis.grid(axis='y',alpha=.25,ls='--'); axis.set_axisbelow(True)
    for i, axis in enumerate((ax,bx)):
        axis.yaxis.labelpad = Y_LABEL_PAD
        if Y_TICKS[i] is not None: axis.set_yticks(Y_TICKS[i])
        if Y_LIMITS[i] is not None: axis.set_ylim(*Y_LIMITS[i])
    out.mkdir(parents=True, exist_ok=True)
    suffix = '_all_indices' if all_indices else ''
    stem=out/f'FigS6_HGB_{scenario}_{metric}{suffix}'

    fig.subplots_adjust(
        left=0.08,
        right=0.98,
        bottom=0.15,
        top=0.90,
        wspace=0.25,
    )

    fig.savefig(stem.with_suffix('.png'),dpi=DPI,bbox_inches=None,facecolor='white')
    plt.close(fig)
    print(pd.DataFrame({'strategy':STRATEGIES,'median_delta':[np.median(v) for v in valid],'improved_n':counts,'valid_n':[len(v) for v in valid],'improved_pct':pct}).to_string(index=False))
    print('Saved:',stem.with_suffix('.png'))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("stage", nargs="?", default="selection",
                        choices=["selection", "correlations", "all", "plan", "plot"])
    common_args(parser)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sensitivity", action="store_true", help="Run main, buffer50 and k5")
    group.add_argument("--scenario", choices=INDEX_SCENARIOS)
    parser.add_argument("--all-indices", action="store_true", help="Include extra descriptors")
    parser.add_argument("--max-combinations", type=int, default=MAX_COMBINATIONS,
                        help="Number of random donor combinations for correlations")
    parser.add_argument("--plot", action="store_true", help="Create Fig. S6 after selection")
    parser.add_argument("--metric", choices=METRICS, default="nrmse_sd", help="Metric to plot")
    args = parser.parse_args()
    scenarios = list(INDEX_SCENARIOS) if args.sensitivity else [args.scenario or "main"]
    if args.stage == "plot":
        for name in scenarios:
            plot_selection(args.out.expanduser().resolve(), name, args.all_indices, args.metric)
        return
    if args.plot and args.stage not in ("selection", "all"):
        parser.error("--plot requires a selection or all run")
    args = resolve_args(args)
    require(args.max_combinations >= 3, "At least three combinations are required")
    ids, obs, _ = prepare_inputs(args)
    definitions, pair = load_descriptors(args.out, ids, obs, args.all_indices)
    db = open_cache(args.out)
    try:
        for name in scenarios:
            run_scenario(args, ids, obs, db, definitions, pair, name)
    finally:
        db.close()
    if args.plot:
        for name in scenarios:
            plot_selection(args.out, name, args.all_indices, args.metric)
    print("DONE:", args.out, flush=True)


if __name__ == "__main__":
    main()
