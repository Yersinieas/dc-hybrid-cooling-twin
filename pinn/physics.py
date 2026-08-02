"""
Analytic physics relations reused as physics-loss terms in the PINN.

These mirror the exact equations in src/models/chain.py and
src/models/chiller_plant.py — the PINN is not learning these relations from
scratch, it is being *penalized* for predicting outputs that violate them.
Keeping the analytic form here (rather than importing chain.py directly)
keeps the PINN module dependency-light and makes the embedded physics
explicit and readable in one place.
"""
import torch

from src.config import (
    ChillerParams,
    CoolingTowerParams,
    GeothermalAbsorptionParams,
    SeawaterHXParams,
    T0_KELVIN_OFFSET,
)
from src.models.chain import T_CHW_SUPPLY_DESIGN_C
from src.metrics import AUX_POWER_FRACTION_OF_IT

CHILLER = ChillerParams()
SEAWATER = SeawaterHXParams()
ABSORPTION = GeothermalAbsorptionParams()

T_EVAP_K = T_CHW_SUPPLY_DESIGN_C + T0_KELVIN_OFFSET


def cop_carnot_analytic(t_ambient_c: torch.Tensor, is_seawater: torch.Tensor) -> torch.Tensor:
    """
    COP_carnot = T_evap / (T_cond - T_evap), with T_cond depending on the
    rejection route (fixed seawater supply vs. ambient-tracking wet-bulb
    approximation for the cooling tower) — same logic as run_chain().
    is_seawater: 1.0 where rejection_mode == 'seawater', else 0.0
    """
    heat_sink_c = is_seawater * SEAWATER.t_seawater_supply_c + (1 - is_seawater) * (
        t_ambient_c - 2.0
    )
    t_cond_k = heat_sink_c + CHILLER.t_cond_approach_c + T0_KELVIN_OFFSET
    delta_t = torch.clamp(t_cond_k - T_EVAP_K, min=1e-3)
    return T_EVAP_K / delta_t


def pue_from_cop(chiller_cop: torch.Tensor, used_geothermal: torch.Tensor) -> torch.Tensor:
    """
    PUE = 1 + aux_fraction + (1 - offset_fraction) / COP
    Exact algebraic consequence of the energy balance in run_chain() when the
    geothermal branch (if active) offsets a fixed fraction of chiller duty.
    """
    offset_fraction = used_geothermal * ABSORPTION.max_offset_fraction
    return 1.0 + AUX_POWER_FRACTION_OF_IT + (1.0 - offset_fraction) / chiller_cop


def violation_rates(pred: torch.Tensor, t_ambient_c: torch.Tensor, is_seawater: torch.Tensor) -> dict:
    """
    Evaluation-only metrics (not used in training loss): fraction of
    predictions that break each physical constraint.
    """
    _, wue_pred, cop_pred = pred[:, 0], pred[:, 1], pred[:, 2]

    cop_carnot = cop_carnot_analytic(t_ambient_c, is_seawater)
    second_law_violation_rate = (cop_pred > cop_carnot).float().mean().item()

    seawater_mask = is_seawater > 0.5
    if seawater_mask.sum() > 0:
        # threshold at 0.1 L/kWh: "materially nonzero" relative to the
        # cooling-tower WUE scale (~0-2 L/kWh). Softplus output is always
        # strictly >0, so a near-zero threshold would flag every prediction.
        seawater_wue_violation_rate = (wue_pred[seawater_mask] > 0.1).float().mean().item()
        seawater_wue_mean_magnitude = wue_pred[seawater_mask].mean().item()
    else:
        seawater_wue_violation_rate = 0.0
        seawater_wue_mean_magnitude = 0.0

    return {
        "second_law_violation_rate": second_law_violation_rate,
        "seawater_wue_violation_rate": seawater_wue_violation_rate,
        "seawater_wue_mean_magnitude": seawater_wue_mean_magnitude,
    }
