"""
IT rack (liquid-cooled) energy balance.

Simplest possible control volume: all electrical power drawn by the rack at
a given utilisation ends up as heat picked up by the coolant loop (no other
loss paths modelled in v1 — no air-side leakage, no PSU losses split out).
"""
from dataclasses import dataclass

from src.config import CP_WATER, RackParams


@dataclass
class RackState:
    q_watts: float       # heat generated (= electrical power draw)
    t_in_c: float         # coolant supply temp
    t_out_c: float        # coolant return temp
    m_dot: float          # kg/s


def rack_heat_from_load(utilisation: float, params: RackParams) -> float:
    """
    Q_IT [W] as a function of utilisation (0-1).
    ASSUMPTION: linear scaling between an idle floor (30% of max) and full
    load. Replace with a real power-vs-utilisation curve if you have rack
    telemetry.
    """
    utilisation = max(0.0, min(1.0, utilisation))
    idle_fraction = 0.3
    p_max_w = params.max_rack_power_kw * 1000.0
    return p_max_w * (idle_fraction + (1 - idle_fraction) * utilisation)


def rack_energy_balance(q_watts: float, params: RackParams) -> RackState:
    """
    Given heat load Q [W] and rack coolant flow rate, compute return temp:
        Q = m_dot * cp * (T_out - T_in)
    """
    t_in = params.t_supply_target_c
    m_dot = params.m_dot_coolant
    delta_t = q_watts / (m_dot * CP_WATER)
    t_out = t_in + delta_t
    return RackState(q_watts=q_watts, t_in_c=t_in, t_out_c=t_out, m_dot=m_dot)
