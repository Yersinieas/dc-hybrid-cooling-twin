"""
Vapour-compression chiller plant.

Energy balance:  Q_cond = Q_evap + W_comp
COP model:       COP_actual = eta_II * COP_carnot(T_evap, T_cond)
                 COP_carnot = T_evap / (T_cond - T_evap)   [Kelvin]

This is a second-law-referenced model rather than a fitted manufacturer
curve — good enough to keep COP physically bounded (COP <= COP_carnot) while
you don't yet have a datasheet. Swap in a fitted curve (e.g. from an MHI
GART-series or similar centrifugal chiller datasheet) when available.
"""
from dataclasses import dataclass

from src.config import ChillerParams, c_to_k


def part_load_multiplier(plr: float, params: ChillerParams) -> float:
    """Quadratic COP-vs-PLR multiplier, fit to real chiller data. Clipped to fit range."""
    plr_clipped = max(0.25, min(1.0, plr))
    m = params.plr_curve_c2 * plr_clipped**2 + params.plr_curve_c1 * plr_clipped + params.plr_curve_c0
    return max(0.3, m)  # safety floor, avoids nonsense at curve extremes


@dataclass
class ChillerResult:
    q_evap_w: float
    q_cond_w: float
    w_comp_w: float
    cop_actual: float
    cop_carnot: float
    cop_full_load: float
    plr: float
    t_evap_c: float
    t_cond_c: float


def chiller_plant(
    q_evap_w: float,
    t_evap_c: float,
    t_heat_sink_c: float,
    params: ChillerParams,
) -> ChillerResult:
    """
    q_evap_w: cooling duty required at the evaporator (from CDU cold side)
    t_evap_c: chilled water supply temperature (evaporator side)
    t_heat_sink_c: temperature of whatever the condenser rejects into
                   (seawater supply temp, or cooling tower approach temp)

    COP = eta_II * COP_carnot(T) * part_load_multiplier(PLR) — condenser
    temperature enters via COP_carnot, load enters via the PLR curve.
    """
    t_cond_c = t_heat_sink_c + params.t_cond_approach_c

    t_evap_k = c_to_k(t_evap_c)
    t_cond_k = c_to_k(t_cond_c)

    delta_t = max(t_cond_k - t_evap_k, 1e-3)  # avoid divide-by-zero
    cop_carnot = t_evap_k / delta_t
    cop_full_load = params.eta_ii * cop_carnot

    plr = q_evap_w / params.q_rated_w if params.q_rated_w > 0 else 0.0
    cop_actual = cop_full_load * part_load_multiplier(plr, params)

    w_comp_w = q_evap_w / cop_actual
    q_cond_w = q_evap_w + w_comp_w

    return ChillerResult(
        q_evap_w=q_evap_w,
        q_cond_w=q_cond_w,
        w_comp_w=w_comp_w,
        cop_actual=cop_actual,
        cop_carnot=cop_carnot,
        cop_full_load=cop_full_load,
        plr=plr,
        t_evap_c=t_evap_c,
        t_cond_c=t_cond_c,
    )
