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
    water_evap_kg_s: float
    t_cold_water_out_c: float


def cooling_tower_reject(
    q_reject_w: float,
    t_wet_bulb_c: float,
    params: CoolingTowerParams,
) -> CoolingTowerResult:
    """
    Simplified evaporative cooling tower model.
    ASSUMPTION: water evaporation estimated via a rule-of-thumb fraction of
    circulated flow per degree C of range, rather than a full Merkel-number
    integration. This is adequate to show the WUE tradeoff vs seawater
    rejection; refine with a proper Merkel model if your FYP needs tower
    sizing accuracy.
    """
    t_cold_water_out_c = t_wet_bulb_c + params.approach_c
    # circulated water flow implied by the heat duty and design range
    m_dot_circulated = q_reject_w / (4186.0 * params.range_c)
    evap_fraction = params.evap_fraction_of_range * params.range_c
    water_evap_kg_s = m_dot_circulated * evap_fraction
    return CoolingTowerResult(
        q_reject_w=q_reject_w,
        water_evap_kg_s=water_evap_kg_s,
        t_cold_water_out_c=t_cold_water_out_c,
    )
