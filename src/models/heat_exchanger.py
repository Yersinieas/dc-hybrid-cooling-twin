"""
Generic effectiveness-NTU heat exchanger relations, shared by the CDU
(liquid-liquid) and the seawater HX. Counter-flow configuration assumed
(most conservative / representative for plate HX designs used in CDUs and
marine cooling skids).
"""
from dataclasses import dataclass

from src.config import CP_WATER


@dataclass
class HXResult:
    q_watts: float
    effectiveness: float
    ntu: float
    t_hot_out_c: float
    t_cold_out_c: float


def counterflow_effectiveness(ntu: float, c_r: float) -> float:
    """Counter-flow HX effectiveness as a function of NTU and capacity ratio."""
    if c_r >= 1.0 - 1e-9:
        return ntu / (1.0 + ntu)
    exp_term = pow(2.71828182845905, -ntu * (1 - c_r))
    return (1 - exp_term) / (1 - c_r * exp_term)


def solve_hx(
    ua: float,
    m_dot_hot: float,
    m_dot_cold: float,
    t_hot_in_c: float,
    t_cold_in_c: float,
    cp_hot: float = CP_WATER,
    cp_cold: float = CP_WATER,
) -> HXResult:
    """
    Effectiveness-NTU solve for a counter-flow HX.
    Q = eps * C_min * (T_hot_in - T_cold_in)
    """
    c_hot = m_dot_hot * cp_hot
    c_cold = m_dot_cold * cp_cold
    c_min = min(c_hot, c_cold)
    c_max = max(c_hot, c_cold)
    c_r = c_min / c_max if c_max > 0 else 0.0

    ntu = ua / c_min if c_min > 0 else 0.0
    eps = counterflow_effectiveness(ntu, c_r)

    q = eps * c_min * (t_hot_in_c - t_cold_in_c)

    t_hot_out = t_hot_in_c - q / c_hot if c_hot > 0 else t_hot_in_c
    t_cold_out = t_cold_in_c + q / c_cold if c_cold > 0 else t_cold_in_c

    return HXResult(
        q_watts=q,
        effectiveness=eps,
        ntu=ntu,
        t_hot_out_c=t_hot_out,
        t_cold_out_c=t_cold_out,
    )
