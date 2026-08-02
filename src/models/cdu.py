"""
CDU (coolant distribution unit): liquid-liquid HX between the rack loop
(hot side, coming back from the racks) and the chilled-water secondary loop
(cold side).
"""
from src.config import CDUParams
from src.models.heat_exchanger import HXResult, solve_hx


def cdu_transfer(
    t_rack_return_c: float,
    m_dot_rack: float,
    t_chw_supply_c: float,
    params: CDUParams,
) -> HXResult:
    return solve_hx(
        ua=params.ua,
        m_dot_hot=m_dot_rack,
        m_dot_cold=params.m_dot_secondary,
        t_hot_in_c=t_rack_return_c,
        t_cold_in_c=t_chw_supply_c,
    )
