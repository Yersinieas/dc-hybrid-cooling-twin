"""
Heat rejection branch: seawater HX (effectiveness-NTU, closed-loop, no water
consumption) and cooling tower (evaporative, consumes water — this is where
WUE actually comes from).
"""
from dataclasses import dataclass

from src.config import CoolingTowerParams, H_FG_WATER, RHO_WATER, SeawaterHXParams
from src.models.heat_exchanger import HXResult, solve_hx


def seawater_reject(
    t_cond_c: float,
    m_dot_condenser: float,
    params: SeawaterHXParams,
) -> HXResult:
    """Closed loop condenser water rejects heat to seawater via a plate HX."""
    return solve_hx(
        ua=params.ua,
        m_dot_hot=m_dot_condenser,
        m_dot_cold=params.m_dot_seawater,
        t_hot_in_c=t_cond_c,
        t_cold_in_c=params.t_seawater_supply_c,
    )


@dataclass
class CoolingTowerResult:
    q_reject_w: float
    evaporation_kg_s: float
    drift_kg_s: float
    blowdown_kg_s: float
    water_makeup_kg_s: float  # total = evap + drift + blowdown, what WUE should use
    t_cold_water_out_c: float


def cooling_tower_reject(
    q_reject_w: float,
    t_wet_bulb_c: float,
    params: CoolingTowerParams,
) -> CoolingTowerResult:
    """
    Standard cooling tower water balance: M = E + D + B.
    E = 0.00085 * flow * range(F) (CTI/industry constant, converted to per-C).
    D = drift_fraction * flow.
    B = E / (COC - 1).
    """
    t_cold_water_out_c = t_wet_bulb_c + params.approach_c
    m_dot_circulated = q_reject_w / (4186.0 * params.range_c)

    evap_const_per_c = 0.00085 * 1.8  # per-F constant -> per-C
    evaporation_kg_s = evap_const_per_c * m_dot_circulated * params.range_c
    drift_kg_s = params.drift_fraction * m_dot_circulated
    blowdown_kg_s = evaporation_kg_s / (params.cycles_of_concentration - 1)
    water_makeup_kg_s = evaporation_kg_s + drift_kg_s + blowdown_kg_s

    return CoolingTowerResult(
        q_reject_w=q_reject_w,
        evaporation_kg_s=evaporation_kg_s,
        drift_kg_s=drift_kg_s,
        blowdown_kg_s=blowdown_kg_s,
        water_makeup_kg_s=water_makeup_kg_s,
        t_cold_water_out_c=t_cold_water_out_c,
    )
