# Next steps (v3: PIKAN)

## Where things stand

- **v1**: `src/` — reduced-order physics chain (rack -> CDU -> chiller ->
  seawater HX / cooling tower, optional geothermal-absorption offset).
  Parameters tightened against real sources (AHRI chiller COP, Singapore
  Strait SST, CTI water-balance formulas, chiller part-load curve fit to
  real vendor data). `python -m src.simulate` regenerates
  `data/synthetic/chain_sweep.csv`.
- **v2 (done)**: `pinn/` — PINN predicting 6 targets (pue, wue_l_per_kwh,
  chiller_cop, t_rack_return_c, t_cond_c, total_exergy_destroyed_w) from
  [utilisation, t_ambient_c, is_cooling_tower, used_geothermal]. Split WUE
  heads per rejection_mode (`pinn/model.py`) eliminate a gradient-leakage
  bug found during ablation. Physics loss = energy-balance consistency +
  second-law COP<=Carnot hinge + seawater-WUE~=0 constraint
  (`pinn/physics.py`, `pinn/train.py`). Validated against a plain-MLP
  baseline (`pinn/baseline_model.py`) across full/sparse/noisy-label regimes:
  `experiments/run_low_data_experiment.py` ->
  `experiments/baseline_vs_pinn_low_data.md` + `.csv`.
- **v3 (in progress)**: `pikan/` — ChebyKAN variant (Chebyshev-polynomial
  edge functions instead of B-splines) with the *same* input/output
  interface as the PINN, reusing `pinn/physics.py` and `pinn/train.py`'s
  `Y_SCALE`/`TARGET_LABELS`/`physics_loss` unchanged (architecture-agnostic
  by design). `python -m pikan.train` trains it standalone; converges to
  comparable accuracy to the PINN with no extra tuning. `tests/test_pikan.py`
  covers output bounds and confirms it trains with the shared physics loss.

## Immediate next steps for v3

1. **Comparison experiment** (not yet built): a script like
   `experiments/compare_pinn_vs_pikan.py` that trains both on the same
   full/sparse/noisy regimes as `run_low_data_experiment.py`, and reports:
   - accuracy (val MAE per target, same 6 targets)
   - convergence (loss vs. epoch curves — PIKAN converges in a comparable
     epoch count in early testing, worth confirming systematically)
   - interpretability (a KAN's per-edge Chebyshev coefficients are directly
     plottable 1D functions — extract and describe/plot one or two
     representative edges, e.g. utilisation -> pue, as the concrete
     interpretability payoff an MLP can't offer)
2. Write results to `experiments/pinn_vs_pikan_comparison.md` + `.csv`,
   same style as the existing low-data report.
3. Update `README.md` roadmap once v3 has a real comparison, not just a
   standalone training run.
4. Optional stretch: try the original B-spline KAN (not just ChebyKAN) if
   the comparison motivates it — would need a new dependency or a
   from-scratch spline layer, currently out of scope.

## Conventions to keep following

- Every parameter placeholder gets a short `# ASSUMPTION:` or sourced
  comment (see `src/config.py` for the pattern).
- New model architectures reuse `pinn/physics.py` and `pinn/data_utils.py`
  unchanged rather than duplicating loss/data logic — keeps PINN vs PIKAN
  (vs any future architecture) a fair, minimal-diff comparison.
- Run `pytest -q` after any change; all tests should stay green before
  regenerating experiment reports.
