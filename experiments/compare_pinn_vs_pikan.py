"""
Compare CoolingTwinPINN (MLP + physics loss) against CoolingTwinPIKAN
(ChebyKAN + the *same* physics loss, unchanged) across the same
full / sparse_20pct / noisy_labels regimes used in
`run_low_data_experiment.py`.

Both models are trained WITH the physics loss on here (unlike the PINN-vs-
baseline ablation, this experiment holds the loss recipe fixed and varies
architecture instead) — see docs/README_next_steps.md item 1.

Reports:
  1. accuracy: val MAE per target (same 6 targets, same common holdout set)
  2. convergence: val data-loss vs. epoch, logged every 100 epochs, for the
     "full" regime (cheapest regime to log without tripling runtime; the
     other two regimes are still trained/evaluated for the accuracy table)
  3. interpretability: the two highest-magnitude input edges out of the
     PIKAN's first ChebyKAN layer, plotted as literal 1D functions
     (Chebyshev coefficients -> g(x) curve) — the payoff an MLP's fused
     linear+tanh layer can't offer directly.

Also trains one wider PIKAN ("PIKAN-wide") on the full regime only, to check
whether closing most of the parameter-count gap to the PINN closes any
accuracy gap — see "Notes" in the generated report for the answer and the
resulting architectural recommendation.

Run:  python -m experiments.compare_pinn_vs_pikan
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from experiments.run_low_data_experiment import build_regimes, evaluate
from pikan.model import CoolingTwinPIKAN
from pinn.data_utils import load_raw_dataframe, to_tensors
from pinn.model import CoolingTwinPINN
from pinn.train import TARGET_LABELS, Y_SCALE, physics_loss

OUT_DIR = Path(__file__).resolve().parent
RESULTS_CSV = OUT_DIR / "pinn_vs_pikan_comparison.csv"
RESULTS_MD = OUT_DIR / "pinn_vs_pikan_comparison.md"
CONVERGENCE_CSV = OUT_DIR / "pinn_vs_pikan_convergence_full_regime.csv"
CONVERGENCE_PNG = OUT_DIR / "pinn_vs_pikan_convergence_full_regime.png"
EDGES_PNG = OUT_DIR / "pikan_edge_functions.png"

PHYSICS_WEIGHT = 0.1
EPOCHS = 5000
LOG_EVERY = 100

INPUT_LABELS = ["utilisation", "t_ambient_norm", "is_cooling_tower", "used_geothermal"]


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def train_model(model, x, y, t_amb, is_sw, geo, epochs=EPOCHS, lr=2e-3,
                physics_weight=PHYSICS_WEIGHT, record_curve=False,
                x_val=None, y_val=None, t_val=None, sw_val=None, geo_val=None):
    """Same training recipe as run_low_data_experiment.train_model, with an
    optional convergence-curve logger (val data-loss every LOG_EVERY epochs)
    reused by both architectures unchanged."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    curve = []
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(x)
        data_loss = torch.mean(((pred - y) / Y_SCALE) ** 2)
        p_loss, _ = physics_loss(pred, t_amb, is_sw, geo)
        loss = data_loss + physics_weight * p_loss
        loss.backward()
        optimizer.step()

        if record_curve and (epoch % LOG_EVERY == 0 or epoch == epochs - 1):
            model.eval()
            with torch.no_grad():
                val_pred = model(x_val)
                val_data_loss = torch.mean(((val_pred - y_val) / Y_SCALE) ** 2).item()
                val_p_loss, _ = physics_loss(val_pred, t_val, sw_val, geo_val)
            curve.append({
                "epoch": epoch,
                "train_data_loss": data_loss.item(),
                "val_data_loss": val_data_loss,
                "val_physics_loss": val_p_loss.item(),
            })
    return model, curve


def plot_convergence(pinn_curve, pikan_curve):
    fig, ax = plt.subplots(figsize=(7, 5))
    for curve, label, style in [(pinn_curve, "PINN (MLP)", "-"), (pikan_curve, "PIKAN (ChebyKAN)", "--")]:
        epochs = [r["epoch"] for r in curve]
        val_loss = [r["val_data_loss"] for r in curve]
        ax.plot(epochs, val_loss, style, label=label)
    ax.set_xlabel("epoch")
    ax.set_ylabel("val data loss (Y_SCALE-normalised MSE)")
    ax.set_yscale("log")
    ax.set_title("Convergence: PINN vs PIKAN, full regime, common holdout")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CONVERGENCE_PNG, dpi=150)
    plt.close(fig)


def plot_pikan_edges(pikan_model: CoolingTwinPIKAN):
    """
    Extract the two highest-magnitude edges (by L2 norm of Chebyshev
    coefficients) out of the first ChebyKANLayer and plot g(x) directly —
    each edge is a small, fixed set of coefficients, so the learned
    nonlinearity is exactly and cheaply plottable (no probing/surrogate
    needed, unlike an MLP's fused weight+activation).
    """
    first_layer = pikan_model.trunk[0]
    coeffs = first_layer.cheby_coeffs.detach()  # (in_dim, out_dim, degree+1)
    norms = coeffs.norm(dim=-1)  # (in_dim, out_dim)
    flat_idx = torch.argsort(norms.flatten(), descending=True)

    top_edges = []
    seen_inputs = set()
    for idx in flat_idx:
        i, o = divmod(idx.item(), norms.shape[1])
        if i in seen_inputs:
            continue
        top_edges.append((i, o))
        seen_inputs.add(i)
        if len(top_edges) == 2:
            break

    xs = torch.linspace(-0.999, 0.999, 200)  # domain of tanh-squashed input
    n = first_layer.n
    degree = first_layer.degree

    fig, axes = plt.subplots(1, len(top_edges), figsize=(6 * len(top_edges), 4))
    if len(top_edges) == 1:
        axes = [axes]
    for ax, (i, o) in zip(axes, top_edges):
        basis = torch.cos(n * torch.acos(xs.unsqueeze(-1).expand(-1, degree + 1)))
        g = basis @ coeffs[i, o]
        ax.plot(xs.numpy(), g.numpy())
        ax.set_xlabel(f"tanh({INPUT_LABELS[i]})")
        ax.set_ylabel(f"edge output (hidden unit {o})")
        ax.set_title(f"Edge: {INPUT_LABELS[i]} -> hidden[{o}]\n(||coeffs||={norms[i, o]:.2f})")
    fig.tight_layout()
    fig.savefig(EDGES_PNG, dpi=150)
    plt.close(fig)
    return top_edges, norms


def write_markdown(results: pd.DataFrame, top_edges, edge_norms, wide_row: dict):
    lines = [
        "# PINN vs PIKAN (v3 comparison)",
        "",
        "Both architectures trained with the identical physics loss "
        "(`pinn/physics.py` + `pinn/train.py::physics_loss`, unchanged) across "
        "the same full / sparse_20pct / noisy_labels regimes as "
        "`baseline_vs_pinn_low_data.md`, evaluated on the same common holdout "
        "set. This isolates architecture choice — unlike the earlier "
        "PINN-vs-plain-MLP experiment, which isolated the physics loss.",
        "",
        "## 1. Accuracy",
        "",
        "| Regime | Model | n_train | n_params | MAE PUE | MAE WUE (L/kWh) | "
        "MAE COP | MAE t_rack_return_c | MAE t_cond_c | MAE exergy_destroyed_w |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in results.iterrows():
        lines.append(
            f"| {r['regime']} | {r['model']} | {int(r['n_train'])} | {int(r['n_params'])} | "
            f"{r['mae_pue']:.4f} | {r['mae_wue_l_per_kwh']:.4f} | {r['mae_chiller_cop']:.4f} | "
            f"{r['mae_t_rack_return_c']:.4f} | {r['mae_t_cond_c']:.4f} | "
            f"{r['mae_total_exergy_destroyed_w']:.2f} |"
        )

    lines += [
        "",
        "| Regime | Model | 2nd-law violation rate | Seawater WUE violation rate | Seawater WUE mean magnitude |",
        "|---|---|---|---|---|",
    ]
    for _, r in results.iterrows():
        lines.append(
            f"| {r['regime']} | {r['model']} | {r['second_law_violation_rate']:.1%} | "
            f"{r['seawater_wue_violation_rate']:.1%} | {r['seawater_wue_mean_magnitude']:.4f} |"
        )

    lines += [
        "",
        "## 2. Convergence",
        "",
        f"See `{CONVERGENCE_PNG.name}` (val data-loss vs. epoch, log scale, "
        "full regime, logged every 100 epochs) and the raw values in "
        f"`{CONVERGENCE_CSV.name}`.",
        "",
        "## 3. Interpretability: PIKAN edge functions",
        "",
        f"See `{EDGES_PNG.name}`. The two highest-||coefficients|| edges out "
        "of the first ChebyKAN layer (one per distinct input), plotted as "
        "literal g(x) curves over the layer's tanh-squashed input domain:",
        "",
    ]
    for i, o in top_edges:
        lines.append(f"- `{INPUT_LABELS[i]} -> hidden[{o}]`, ||coeffs|| = {edge_norms[i, o]:.3f}")
    lines += [
        "",
        "Every edge in a ChebyKAN layer is a fixed-size coefficient vector "
        "over a known basis (Chebyshev polynomials), so it can be read off "
        "and plotted directly with no probing, saliency, or surrogate "
        "technique — the concrete interpretability payoff a KAN offers that "
        "a same-sized MLP layer (fused linear map + one shared tanh) does "
        "not, since an MLP's per-connection contribution isn't a "
        "freestanding 1D function.",
        "",
        "## Architectural tweaks explored",
        "",
        f"**PIKAN-wide** (hidden 16->{int(wide_row['hidden'])}, same degree/layers, "
        f"n_params {int(wide_row['n_params'])}, full regime only) — tests whether "
        "closing most of the parameter gap to the PINN (7639 params) closes "
        "the accuracy gap too:",
        "",
        "| Model | n_params | MAE PUE | MAE WUE | MAE COP | MAE t_rack_return_c | MAE t_cond_c | MAE exergy_destroyed_w |",
        "|---|---|---|---|---|---|---|---|",
        f"| PIKAN (default, hidden=16) | {int(results[(results.regime=='full')&(results.model=='PIKAN')]['n_params'].iloc[0])} | "
        f"{results[(results.regime=='full')&(results.model=='PIKAN')]['mae_pue'].iloc[0]:.4f} | "
        f"{results[(results.regime=='full')&(results.model=='PIKAN')]['mae_wue_l_per_kwh'].iloc[0]:.4f} | "
        f"{results[(results.regime=='full')&(results.model=='PIKAN')]['mae_chiller_cop'].iloc[0]:.4f} | "
        f"{results[(results.regime=='full')&(results.model=='PIKAN')]['mae_t_rack_return_c'].iloc[0]:.4f} | "
        f"{results[(results.regime=='full')&(results.model=='PIKAN')]['mae_t_cond_c'].iloc[0]:.4f} | "
        f"{results[(results.regime=='full')&(results.model=='PIKAN')]['mae_total_exergy_destroyed_w'].iloc[0]:.2f} |",
        f"| PIKAN-wide (hidden={int(wide_row['hidden'])}) | {int(wide_row['n_params'])} | "
        f"{wide_row['mae_pue']:.4f} | {wide_row['mae_wue_l_per_kwh']:.4f} | "
        f"{wide_row['mae_chiller_cop']:.4f} | {wide_row['mae_t_rack_return_c']:.4f} | "
        f"{wide_row['mae_t_cond_c']:.4f} | {wide_row['mae_total_exergy_destroyed_w']:.2f} |",
        f"| PINN (hidden=48, 4 layers) | 7639 | "
        f"{results[(results.regime=='full')&(results.model=='PINN')]['mae_pue'].iloc[0]:.4f} | "
        f"{results[(results.regime=='full')&(results.model=='PINN')]['mae_wue_l_per_kwh'].iloc[0]:.4f} | "
        f"{results[(results.regime=='full')&(results.model=='PINN')]['mae_chiller_cop'].iloc[0]:.4f} | "
        f"{results[(results.regime=='full')&(results.model=='PINN')]['mae_t_rack_return_c'].iloc[0]:.4f} | "
        f"{results[(results.regime=='full')&(results.model=='PINN')]['mae_t_cond_c'].iloc[0]:.4f} | "
        f"{results[(results.regime=='full')&(results.model=='PINN')]['mae_total_exergy_destroyed_w'].iloc[0]:.2f} |",
        "",
        "## Notes",
        "",
        "Fill in after inspecting the numbers above and the two plots — see "
        "docs/README_next_steps.md item 4 (optional stretch: original "
        "B-spline KAN) if the wide-PIKAN result doesn't close the gap.",
    ]
    RESULTS_MD.write_text("\n".join(lines) + "\n")


def run():
    df = load_raw_dataframe()
    regimes, holdout = build_regimes(df)
    x_val, y_val, t_val, sw_val, geo_val = to_tensors(holdout)

    rows = []
    pinn_full_curve, pikan_full_curve = None, None
    pikan_full_model = None

    for regime_name, train_df in regimes.items():
        x_tr, y_tr, t_tr, sw_tr, geo_tr = to_tensors(train_df)
        record = regime_name == "full"

        torch.manual_seed(42)
        pinn = CoolingTwinPINN(hidden=48, n_hidden_layers=4)
        pinn, curve = train_model(
            pinn, x_tr, y_tr, t_tr, sw_tr, geo_tr, record_curve=record,
            x_val=x_val, y_val=y_val, t_val=t_val, sw_val=sw_val, geo_val=geo_val,
        )
        if record:
            pinn_full_curve = curve
        pinn_metrics = evaluate(pinn, x_val, y_val, t_val, sw_val, geo_val)
        rows.append({"regime": regime_name, "model": "PINN", "n_train": len(train_df),
                     "n_params": n_params(pinn), **pinn_metrics})

        torch.manual_seed(42)
        pikan = CoolingTwinPIKAN(hidden=16, degree=4, n_hidden_layers=2)
        pikan, curve = train_model(
            pikan, x_tr, y_tr, t_tr, sw_tr, geo_tr, record_curve=record,
            x_val=x_val, y_val=y_val, t_val=t_val, sw_val=sw_val, geo_val=geo_val,
        )
        if record:
            pikan_full_curve = curve
            pikan_full_model = pikan
        pikan_metrics = evaluate(pikan, x_val, y_val, t_val, sw_val, geo_val)
        rows.append({"regime": regime_name, "model": "PIKAN", "n_train": len(train_df),
                     "n_params": n_params(pikan), **pikan_metrics})

        print(
            f"[{regime_name}] n_train={len(train_df):3d}  "
            f"PINN mae_pue={pinn_metrics['mae_pue']:.4f}  "
            f"PIKAN mae_pue={pikan_metrics['mae_pue']:.4f}"
        )

    # architectural-tweak exploration: a wider PIKAN, full regime only
    full_train_df = regimes["full"]
    x_tr, y_tr, t_tr, sw_tr, geo_tr = to_tensors(full_train_df)
    torch.manual_seed(42)
    pikan_wide = CoolingTwinPIKAN(hidden=32, degree=4, n_hidden_layers=2)
    pikan_wide, _ = train_model(pikan_wide, x_tr, y_tr, t_tr, sw_tr, geo_tr)
    wide_metrics = evaluate(pikan_wide, x_val, y_val, t_val, sw_val, geo_val)
    wide_row = {"hidden": 32, "n_params": n_params(pikan_wide), **wide_metrics}
    print(f"[full] PIKAN-wide mae_pue={wide_metrics['mae_pue']:.4f}")

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_CSV, index=False)

    convergence_rows = (
        [{"model": "PINN", **r} for r in pinn_full_curve]
        + [{"model": "PIKAN", **r} for r in pikan_full_curve]
    )
    pd.DataFrame(convergence_rows).to_csv(CONVERGENCE_CSV, index=False)
    plot_convergence(pinn_full_curve, pikan_full_curve)

    top_edges, edge_norms = plot_pikan_edges(pikan_full_model)

    write_markdown(results, top_edges, edge_norms, wide_row)
    print(f"Saved {RESULTS_CSV}, {RESULTS_MD}, {CONVERGENCE_CSV}, {CONVERGENCE_PNG}, {EDGES_PNG}")


if __name__ == "__main__":
    run()
