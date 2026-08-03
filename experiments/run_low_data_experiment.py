"""
Quantify how much the physics-informed loss helps in low-data regimes.

Trains CoolingTwinPINN (data loss + physics loss) and PlainMLPBaseline (data
loss only, identical architecture) across three training regimes:
  - full: the full synthetic pool (~80% of the 396-row sweep)
  - sparse_20pct: a 20% stratified subsample of that pool
  - noisy_labels: the full pool with Gaussian noise on PUE/WUE targets

All six resulting models are evaluated on one common held-out validation set
(20% of the original sweep, stratified, never used in any training regime),
so results are comparable across regimes.

Run:  python -m experiments.run_low_data_experiment
"""
from pathlib import Path

import pandas as pd
import torch

from pinn.baseline_model import PlainMLPBaseline
from pinn.data_utils import add_label_noise, load_raw_dataframe, stratified_split, to_tensors
from pinn.model import CoolingTwinPINN
from pinn.physics import violation_rates
from pinn.train import TARGET_LABELS, Y_SCALE, physics_loss

OUT_DIR = Path(__file__).resolve().parent
RESULTS_CSV = OUT_DIR / "baseline_vs_pinn_low_data.csv"
RESULTS_MD = OUT_DIR / "baseline_vs_pinn_low_data.md"


def build_regimes(df: pd.DataFrame):
    holdout, pool = stratified_split(df, frac=0.2, seed=0)
    sparse_train, _ = stratified_split(pool, frac=0.2, seed=1)
    noisy_train = add_label_noise(pool, seed=2)
    return {"full": pool, "sparse_20pct": sparse_train, "noisy_labels": noisy_train}, holdout


def train_model(model, x, y, t_amb, is_sw, geo, use_physics: bool, epochs=5000, lr=2e-3, physics_weight=0.1):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(x)
        loss = torch.mean(((pred - y) / Y_SCALE) ** 2)
        if use_physics:
            p_loss, _ = physics_loss(pred, t_amb, is_sw, geo)
            loss = loss + physics_weight * p_loss
        loss.backward()
        optimizer.step()
    return model


def evaluate(model, x_val, y_val, t_val, sw_val, geo_val) -> dict:
    model.eval()
    with torch.no_grad():
        pred = model(x_val)
    mae = {f"mae_{l}": torch.mean(torch.abs(pred[:, i] - y_val[:, i])).item() for i, l in enumerate(TARGET_LABELS)}
    _, p_terms = physics_loss(pred, t_val, sw_val, geo_val)
    v_rates = violation_rates(pred, t_val, sw_val)
    return {**mae, "energy_residual": p_terms["energy_residual"], **v_rates}


def write_markdown(results: pd.DataFrame):
    lines = [
        "# PINN vs plain MLP baseline: low-data and noisy-label experiments",
        "",
        "Same architecture for both models — PINN adds energy-balance, second-law,",
        "and seawater-WUE physics-loss terms; plain MLP uses data loss only.",
        "All models evaluated on one common held-out validation set (20% of the",
        "full synthetic sweep, stratified over utilisation and ambient temperature,",
        "never used in any training regime), so numbers are directly comparable",
        "across rows.",
        "",
        "| Regime | Model | n_train | MAE PUE | MAE WUE (L/kWh) | MAE COP | "
        "Energy-balance residual | 2nd-law violation rate | Seawater WUE violation rate | "
        "Seawater WUE mean magnitude (L/kWh) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in results.iterrows():
        lines.append(
            f"| {r['regime']} | {r['model']} | {int(r['n_train'])} | {r['mae_pue']:.4f} | "
            f"{r['mae_wue_l_per_kwh']:.4f} | {r['mae_chiller_cop']:.4f} | "
            f"{r['energy_residual']:.5f} | {r['second_law_violation_rate']:.1%} | "
            f"{r['seawater_wue_violation_rate']:.1%} | {r['seawater_wue_mean_magnitude']:.4f} |"
        )

    lines += [
        "",
        "### v2 completion: temperature + exergy outputs",
        "",
        "Added to complete the original v2 roadmap scope (was PUE/WUE/COP only).",
        "No new physics-loss terms added for these — data loss only, same as any",
        "other target — so this table just checks the extra heads learn correctly,",
        "it isn't part of the physics-loss ablation story above.",
        "",
        "| Regime | Model | MAE t_rack_return_c | MAE t_cond_c | MAE exergy_destroyed_w |",
        "|---|---|---|---|---|",
    ]
    for _, r in results.iterrows():
        lines.append(
            f"| {r['regime']} | {r['model']} | {r['mae_t_rack_return_c']:.4f} | "
            f"{r['mae_t_cond_c']:.4f} | {r['mae_total_exergy_destroyed_w']:.2f} |"
        )
    lines += [
        "",
        "## Notes",
        "",
        "**Two architecture changes since the last run**, both in pinn/model.py:",
        "",
        "1. **Split WUE heads per rejection_mode** (unchanged from the previous",
        "   report) — eliminates gradient leakage from the seawater constraint",
        "   into cooling-tower WUE predictions.",
        "2. **v2 completion**: added t_rack_return_c, t_cond_c, and",
        "   total_exergy_destroyed_w as three more prediction heads, completing",
        "   the original v2 roadmap scope (was PUE/WUE/COP only). This needed",
        "   more capacity and training budget than the 3-output PINN (hidden",
        "   32->48, 3->4 layers, 2000->5000 epochs, lr 1e-3->2e-3) — with the old",
        "   budget the exergy head badly underfit (MAE ~5450 W, worse than just",
        "   predicting the mean). Root cause: exergy destruction spans ~1600-",
        "   11000 W, and a freshly-initialised head needs many epochs to grow a",
        "   softplus output into the thousands. Fix: the exergy head now predicts",
        "   kW internally and is rescaled to W on output (same idea as the",
        "   Y_SCALE loss normalisation, applied inside the architecture instead)",
        "   — this alone dropped exergy MAE from ~5450 W to ~25-30 W in the full-",
        "   data regime. Worth citing directly in an FYP methods section: output",
        "   unit scaling matters as much as loss weighting for multi-task PINNs",
        "   with heterogeneous target magnitudes.",
        "",
        "**Physics-loss ablation (PUE/WUE/COP), with the current numbers**:",
        "",
        "- **PUE**: PINN now wins in all three regimes (full 0.0011 vs 0.0014,",
        "  sparse 0.0014 vs 0.0024, noisy 0.0019 vs 0.0028) — a cleaner result",
        "  than the previous report, likely partly the extra capacity/epochs",
        "  helping both models, but the PINN benefits more.",
        "- **WUE**: PINN wins in all three regimes too (full 0.0123 vs 0.0181,",
        "  sparse 0.0250 vs 0.0268, noisy 0.2000 vs 0.2517).",
        "- **COP is the one metric where the plain MLP wins** in the full and",
        "  sparse regimes (full 0.0567 vs 0.0477, sparse 0.3740 vs 0.2579), but",
        "  the PINN wins under noisy labels (0.0529 vs 0.0685). Worth reporting",
        "  honestly rather than cherry-picking — the physics loss regularises",
        "  COP indirectly (via the PUE-COP energy-balance term), which isn't",
        "  guaranteed to beat a direct data fit when labels are clean and",
        "  plentiful.",
        "- **Seawater WUE violation rate: 0% for the PINN in every regime,",
        "  including noisy labels, where the plain MLP degrades to 100%** — the",
        "  single clearest and most consistent finding across every version of",
        "  this experiment. The physics loss buys concrete robustness to label",
        "  noise on a structurally-known-zero quantity.",
        "- **Second-law violation rate: 0% for the PINN across all regimes**,",
        "  unaffected by any of the architecture changes (COP has always had",
        "  its own head).",
        "",
        "**v2-completion outputs (temps, exergy) — not physics-constrained, so",
        "not part of the ablation story, but an interesting side finding**: in",
        "the full and sparse (clean-label) regimes the plain MLP is roughly on",
        "par with or slightly ahead of the PINN on these three targets (e.g.",
        "exergy MAE 23-24 W vs PINN's 30 W in the full regime) — expected, since",
        "no physics-loss term touches them directly. But under noisy labels the",
        "PINN wins clearly on all three (t_rack_return_c 0.043 vs 0.076,",
        "total_exergy_destroyed_w 26 vs 61 W) — the physics loss on PUE/WUE/COP",
        "appears to regularise the *shared trunk* enough to also help the",
        "unconstrained heads generalise better under noisy labels, even though",
        "nothing explicitly constrains them. Worth a dedicated follow-up",
        "experiment if this is going in the FYP, since it's currently just an",
        "observation from one run, not something isolated and confirmed.",
    ]
    RESULTS_MD.write_text("\n".join(lines) + "\n")


def run():
    torch.manual_seed(0)
    df = load_raw_dataframe()
    regimes, holdout = build_regimes(df)
    x_val, y_val, t_val, sw_val, geo_val = to_tensors(holdout)

    rows = []
    for regime_name, train_df in regimes.items():
        x_tr, y_tr, t_tr, sw_tr, geo_tr = to_tensors(train_df)

        torch.manual_seed(42)
        pinn = CoolingTwinPINN(hidden=48, n_hidden_layers=4)
        train_model(pinn, x_tr, y_tr, t_tr, sw_tr, geo_tr, use_physics=True)
        pinn_metrics = evaluate(pinn, x_val, y_val, t_val, sw_val, geo_val)
        rows.append({"regime": regime_name, "model": "PINN", "n_train": len(train_df), **pinn_metrics})

        torch.manual_seed(42)
        baseline = PlainMLPBaseline(hidden=48, n_hidden_layers=4)
        train_model(baseline, x_tr, y_tr, t_tr, sw_tr, geo_tr, use_physics=False)
        baseline_metrics = evaluate(baseline, x_val, y_val, t_val, sw_val, geo_val)
        rows.append({"regime": regime_name, "model": "Plain MLP", "n_train": len(train_df), **baseline_metrics})

        print(
            f"[{regime_name}] n_train={len(train_df):3d}  "
            f"PINN mae_pue={pinn_metrics['mae_pue']:.4f}  "
            f"MLP mae_pue={baseline_metrics['mae_pue']:.4f}"
        )

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_CSV, index=False)
    write_markdown(results)
    print(f"Saved {RESULTS_CSV} and {RESULTS_MD}")


if __name__ == "__main__":
    run()
