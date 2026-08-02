"""
Figures of merit: PUE, WUE, and a simplified exergy destruction estimate.

ASSUMPTION: PUE here only counts modelled electrical loads (IT + chiller
compressor + a placeholder auxiliary/pump fraction). Real PUE also includes
lighting, UPS losses, etc. — this is a "cooling PUE" proxy, documented as
such so nobody mistakes it for a certified PUE figure.
"""
from dataclasses import dataclass

from src.config import H_FG_WATER, T0_C, c_to_k

AUX_POWER_FRACTION_OF_IT = 0.05  # ASSUMPTION: pumps/fans/controls placeholder


@dataclass
class ChainMetrics:
    pue: float
    wue_l_per_kwh: float
    total_exergy_destroyed_w: float
    chiller_second_law_efficiency: float


def compute_pue(q_it_w: float, w_comp_w: float) -> float:
    aux_w = AUX_POWER_FRACTION_OF_IT * q_it_w
    total_facility_w = q_it_w + w_comp_w + aux_w
    return total_facility_w / q_it_w if q_it_w > 0 else float("nan")


def compute_wue(q_it_w: float, water_evap_kg_s: float) -> float:
    """Litres of water per kWh of IT energy delivered."""
    if q_it_w <= 0:
        return 0.0
    kwh_it_per_s = q_it_w / 3.6e6
    l_per_s = water_evap_kg_s  # 1 kg water ~= 1 L
    return l_per_s / kwh_it_per_s if kwh_it_per_s > 0 else 0.0


def hx_exergy_destroyed_w(q_w: float, t_hot_in_c: float, t_cold_in_c: float) -> float:
    """
    First-pass exergy destruction estimate for a heat exchanger, using inlet
    temperatures only (not integrated across the HX). Adequate for a v1
    relative comparison between rejection branches, not a precise figure.
        S_gen = Q * (1/T_cold - 1/T_hot)
        X_destroyed = T0 * S_gen
    """
    t_hot_k = c_to_k(t_hot_in_c)
    t_cold_k = c_to_k(t_cold_in_c)
    if t_hot_k <= 0 or t_cold_k <= 0:
        return 0.0
    s_gen = q_w * (1.0 / t_cold_k - 1.0 / t_hot_k)
    return max(0.0, c_to_k(T0_C) * s_gen)


def chiller_exergy_destroyed_w(w_comp_w: float, eta_ii: float) -> float:
    """Exergy destroyed in the chiller ~ work input not converted to useful cooling exergy."""
    return w_comp_w * (1.0 - eta_ii)
