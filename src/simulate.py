"""
Sweep utilisation x ambient temperature x rejection mode x geothermal on/off
to generate a synthetic ground-truth dataset for later PINN training.

Run:  python -m src.simulate
"""
import itertools
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from src.config import SG_AMBIENT
from src.models.chain import run_chain

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "synthetic" / "chain_sweep.csv"


def generate_sweep(n_utilisation: int = 11, n_ambient: int = 9) -> pd.DataFrame:
    utilisations = [i / (n_utilisation - 1) for i in range(n_utilisation)]
    ambients = [
        SG_AMBIENT.t_min_c
        + i * (SG_AMBIENT.t_extreme_c - SG_AMBIENT.t_min_c) / (n_ambient - 1)
        for i in range(n_ambient)
    ]
    rejection_modes = ["seawater", "cooling_tower"]
    geothermal_options = [False, True]

    rows = []
    for utilisation, t_ambient, mode, use_geo in itertools.product(
        utilisations, ambients, rejection_modes, geothermal_options
    ):
        result = run_chain(
            utilisation=utilisation,
            t_ambient_c=t_ambient,
            rejection_mode=mode,
            use_geothermal=use_geo,
        )
        row = asdict(result)
        row["utilisation"] = utilisation
        row["t_ambient_c"] = t_ambient
        rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    df = generate_sweep()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(df)} rows to {OUTPUT_PATH}")
    print(df[["utilisation", "t_ambient_c", "rejection_mode", "used_geothermal", "pue", "wue_l_per_kwh"]].head(10))


if __name__ == "__main__":
    main()
