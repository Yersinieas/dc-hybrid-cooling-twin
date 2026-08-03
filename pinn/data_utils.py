"""
Shared data utilities: load CSV -> tensors, stratified splitting, label noise.
Used by pinn/train.py and experiments/run_low_data_experiment.py so both
build datasets the same way.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "synthetic" / "chain_sweep.csv"
T_AMBIENT_MIN, T_AMBIENT_MAX = 24.0, 37.0


def load_raw_dataframe() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def to_tensors(df: pd.DataFrame):
    """df -> (x, y, t_ambient_raw, is_seawater, used_geo) tensors.
    y columns: [pue, wue_l_per_kwh, chiller_cop, t_rack_return_c, t_cond_c,
    total_exergy_destroyed_w] — order matters, pinn/model.py outputs match it.
    """
    is_seawater = (df["rejection_mode"] == "seawater").astype(float).values
    is_cooling_tower = 1.0 - is_seawater
    used_geo = df["used_geothermal"].astype(float).values
    t_ambient_norm = (df["t_ambient_c"].values - T_AMBIENT_MIN) / (T_AMBIENT_MAX - T_AMBIENT_MIN)

    x = np.stack([df["utilisation"].values, t_ambient_norm, is_cooling_tower, used_geo], axis=1)
    y = np.stack(
        [
            df["pue"].values,
            df["wue_l_per_kwh"].values,
            df["chiller_cop"].values,
            df["t_rack_return_c"].values,
            df["t_cond_c"].values,
            df["total_exergy_destroyed_w"].values,
        ],
        axis=1,
    )
    t_ambient_raw = df["t_ambient_c"].values

    return (
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
        torch.tensor(t_ambient_raw, dtype=torch.float32),
        torch.tensor(is_seawater, dtype=torch.float32),
        torch.tensor(used_geo, dtype=torch.float32),
    )


def stratified_split(df: pd.DataFrame, frac: float, seed: int = 0, n_bins: int = 4):
    """
    Split df into (selected, remaining), sampling `frac` from each
    utilisation x ambient quantile-bin stratum — keeps sparse subsets spread
    across the input space instead of randomly clumped.
    """
    df = df.copy()
    df["_ub"] = pd.qcut(df["utilisation"], q=min(n_bins, df["utilisation"].nunique()), duplicates="drop")
    df["_ab"] = pd.qcut(df["t_ambient_c"], q=min(n_bins, df["t_ambient_c"].nunique()), duplicates="drop")
    df["_stratum"] = df["_ub"].astype(str) + "_" + df["_ab"].astype(str)

    selected_idx = []
    for _, group in df.groupby("_stratum", observed=True):
        n_select = max(1, round(len(group) * frac))
        chosen = group.sample(n=min(n_select, len(group)), random_state=seed)
        selected_idx.extend(chosen.index.tolist())

    drop_cols = ["_ub", "_ab", "_stratum"]
    selected = df.loc[selected_idx].drop(columns=drop_cols)
    remaining = df.drop(index=selected_idx).drop(columns=drop_cols)
    return selected, remaining


def add_label_noise(df: pd.DataFrame, pue_sigma: float = 0.01, wue_sigma: float = 0.5, seed: int = 0) -> pd.DataFrame:
    """Copy of df with Gaussian noise added to PUE/WUE targets (WUE clipped >= 0)."""
    rng = np.random.RandomState(seed)
    noisy = df.copy()
    noisy["pue"] = noisy["pue"] + rng.normal(0, pue_sigma, size=len(noisy))
    noisy["wue_l_per_kwh"] = np.clip(
        noisy["wue_l_per_kwh"] + rng.normal(0, wue_sigma, size=len(noisy)), 0, None
    )
    return noisy
