# PINN vs plain MLP baseline: low-data and noisy-label experiments

Same architecture for both models — PINN adds energy-balance, second-law,
and seawater-WUE physics-loss terms; plain MLP uses data loss only.
All models evaluated on one common held-out validation set (20% of the
full synthetic sweep, stratified over utilisation and ambient temperature,
never used in any training regime), so numbers are directly comparable
across rows.

| Regime | Model | n_train | MAE PUE | MAE WUE (L/kWh) | MAE COP | Energy-balance residual | 2nd-law violation rate | Seawater WUE violation rate | Seawater WUE mean magnitude (L/kWh) |
|---|---|---|---|---|---|---|---|---|---|
| full | PINN | 316 | 0.0011 | 0.0123 | 0.0567 | 0.00000 | 0.0% | 0.0% | 0.0014 |
| full | Plain MLP | 316 | 0.0014 | 0.0181 | 0.0477 | 0.00000 | 0.0% | 0.0% | 0.0017 |
| sparse_20pct | PINN | 67 | 0.0014 | 0.0250 | 0.3740 | 0.00000 | 0.0% | 0.0% | 0.0015 |
| sparse_20pct | Plain MLP | 67 | 0.0024 | 0.0268 | 0.2579 | 0.00001 | 0.0% | 0.0% | 0.0018 |
| noisy_labels | PINN | 316 | 0.0019 | 0.2000 | 0.0529 | 0.00001 | 0.0% | 0.0% | 0.0029 |
| noisy_labels | Plain MLP | 316 | 0.0028 | 0.2517 | 0.0685 | 0.00002 | 0.0% | 100.0% | 0.1959 |

### v2 completion: temperature + exergy outputs

Added to complete the original v2 roadmap scope (was PUE/WUE/COP only).
No new physics-loss terms added for these — data loss only, same as any
other target — so this table just checks the extra heads learn correctly,
it isn't part of the physics-loss ablation story above.

| Regime | Model | MAE t_rack_return_c | MAE t_cond_c | MAE exergy_destroyed_w |
|---|---|---|---|---|
| full | PINN | 0.0367 | 0.0404 | 29.73 |
| full | Plain MLP | 0.0443 | 0.0322 | 23.30 |
| sparse_20pct | PINN | 0.1388 | 0.2239 | 107.90 |
| sparse_20pct | Plain MLP | 0.1360 | 0.1403 | 106.25 |
| noisy_labels | PINN | 0.0430 | 0.0356 | 26.37 |
| noisy_labels | Plain MLP | 0.0761 | 0.0400 | 60.84 |

## Notes

**Two architecture changes since the last run**, both in pinn/model.py:

1. **Split WUE heads per rejection_mode** (unchanged from the previous
   report) — eliminates gradient leakage from the seawater constraint
   into cooling-tower WUE predictions.
2. **v2 completion**: added t_rack_return_c, t_cond_c, and
   total_exergy_destroyed_w as three more prediction heads, completing
   the original v2 roadmap scope (was PUE/WUE/COP only). This needed
   more capacity and training budget than the 3-output PINN (hidden
   32->48, 3->4 layers, 2000->5000 epochs, lr 1e-3->2e-3) — with the old
   budget the exergy head badly underfit (MAE ~5450 W, worse than just
   predicting the mean). Root cause: exergy destruction spans ~1600-
   11000 W, and a freshly-initialised head needs many epochs to grow a
   softplus output into the thousands. Fix: the exergy head now predicts
   kW internally and is rescaled to W on output (same idea as the
   Y_SCALE loss normalisation, applied inside the architecture instead)
   — this alone dropped exergy MAE from ~5450 W to ~25-30 W in the full-
   data regime. Worth citing directly in an FYP methods section: output
   unit scaling matters as much as loss weighting for multi-task PINNs
   with heterogeneous target magnitudes.

**Physics-loss ablation (PUE/WUE/COP), with the current numbers**:

- **PUE**: PINN now wins in all three regimes (full 0.0011 vs 0.0014,
  sparse 0.0014 vs 0.0024, noisy 0.0019 vs 0.0028) — a cleaner result
  than the previous report, likely partly the extra capacity/epochs
  helping both models, but the PINN benefits more.
- **WUE**: PINN wins in all three regimes too (full 0.0123 vs 0.0181,
  sparse 0.0250 vs 0.0268, noisy 0.2000 vs 0.2517).
- **COP is the one metric where the plain MLP wins** in the full and
  sparse regimes (full 0.0567 vs 0.0477, sparse 0.3740 vs 0.2579), but
  the PINN wins under noisy labels (0.0529 vs 0.0685). Worth reporting
  honestly rather than cherry-picking — the physics loss regularises
  COP indirectly (via the PUE-COP energy-balance term), which isn't
  guaranteed to beat a direct data fit when labels are clean and
  plentiful.
- **Seawater WUE violation rate: 0% for the PINN in every regime,
  including noisy labels, where the plain MLP degrades to 100%** — the
  single clearest and most consistent finding across every version of
  this experiment. The physics loss buys concrete robustness to label
  noise on a structurally-known-zero quantity.
- **Second-law violation rate: 0% for the PINN across all regimes**,
  unaffected by any of the architecture changes (COP has always had
  its own head).

**v2-completion outputs (temps, exergy) — not physics-constrained, so
not part of the ablation story, but an interesting side finding**: in
the full and sparse (clean-label) regimes the plain MLP is roughly on
par with or slightly ahead of the PINN on these three targets (e.g.
exergy MAE 23-24 W vs PINN's 30 W in the full regime) — expected, since
no physics-loss term touches them directly. But under noisy labels the
PINN wins clearly on all three (t_rack_return_c 0.043 vs 0.076,
total_exergy_destroyed_w 26 vs 61 W) — the physics loss on PUE/WUE/COP
appears to regularise the *shared trunk* enough to also help the
unconstrained heads generalise better under noisy labels, even though
nothing explicitly constrains them. Worth a dedicated follow-up
experiment if this is going in the FYP, since it's currently just an
observation from one run, not something isolated and confirmed.
