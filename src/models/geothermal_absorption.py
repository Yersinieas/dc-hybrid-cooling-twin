"""
Geothermal-driven single-stage LiBr absorption chiller (Sembawang scenario).

Q_evap_absorption = COP_absorption * Q_generator
Sized as a fraction of the total chilled-water demand it can offset — this
is a "future scenario" branch, not part of the near-term baseline.
"""
from dataclasses import dataclass

from src.config import GeothermalAbsorptionParams


@dataclass
class AbsorptionResult:
    q_generator_w: float
    q_evap_w: float
    offset_applied_w: float


def geothermal_absorption_offset(
    total_chw_demand_w: float,
    params: GeothermalAbsorptionParams,
) -> AbsorptionResult:
    max_offset_w = total_chw_demand_w * params.max_offset_fraction
    q_evap_w = max_offset_w
    q_generator_w = q_evap_w / params.cop_absorption
    return AbsorptionResult(
        q_generator_w=q_generator_w,
        q_evap_w=q_evap_w,
        offset_applied_w=q_evap_w,
    )
