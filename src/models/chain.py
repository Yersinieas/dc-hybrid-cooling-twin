"""
Composes the full hybrid cooling chain:

  AI load -> IT rack -> CDU -> chiller plant -> heat rejection (seawater OR
  cooling tower) with an optional geothermal-absorption offset feeding the
  chilled-water demand in parallel.

v1 modelling choice: steady-state, energy-conservation-first. The CDU's
required duty is set equal to the IT heat load (the loop must carry away
whatever the racks generate); the effectiveness-NTU HX solve is used
*diagnostically* to check whether the configured CDU (UA, flows) can
actually achieve that duty at the given temperatures — if not, this shows
up as `cdu_bottleneck_w`, which is itself a useful digital-twin output
(exactly the kind of design-margin question an operator would want
flagged).
"""
from dataclasses import dataclass
from typing import Literal

from src.config import (
    CDUParams,
    CP_WATER,
    ChillerParams,
    CoolingTowerParams,
    GeothermalAbsorptionParams,
    RackParams,
    SeawaterHXParams,
)
from src.metrics import (
    chiller_exergy_destroyed_w,
    compute_pue,
    compute_wue,
    hx_exergy_destroyed_w,
)
from src.models.cdu import cdu_transfer
from src.models.chiller_plant import chiller_plant
from src.models.geothermal_absorption import geothermal_absorption_offset
from src.models.heat_rejection import cooling_tower_reject, seawater_reject
from src.models.rack import rack_energy_balance, rack_heat_from_load

RejectionMode = Literal["seawater", "cooling_tower"]

T_CHW_SUPPLY_DESIGN_C = 18.0  # ASSUMPTION: chilled-water set point at CDU cold side
CONDENSER_DESIGN_RANGE_C = 5.0  # ASSUMPTION: condenser water range for flow sizing


@dataclass
class ChainResult:
    q_it_w: float
    t_rack_return_c: float
    cdu_bottleneck_w: float
    q_chiller_w: float
    chiller_cop: float
    chiller_cop_carnot: float
    t_cond_c: float
    rejection_mode: RejectionMode
    q_reject_w: float
    water_makeup_kg_s: float
    used_geothermal: bool
    q_geothermal_offset_w: float
    pue: float
    wue_l_per_kwh: float
    total_exergy_destroyed_w: float


def run_chain(
    utilisation: float,
    t_ambient_c: float,
    rejection_mode: RejectionMode = "cooling_tower",
    use_geothermal: bool = False,
    rack_params: RackParams = RackParams(),
    cdu_params: CDUParams = CDUParams(),
    chiller_params: ChillerParams = ChillerParams(),
    seawater_params: SeawaterHXParams = SeawaterHXParams(),
    tower_params: CoolingTowerParams = CoolingTowerParams(),
    absorption_params: GeothermalAbsorptionParams = GeothermalAbsorptionParams(),
) -> ChainResult:
    # NOTE: default params are frozen (immutable) dataclasses, so sharing a
    # single instance across calls as a default argument is safe here.

    # 1. IT rack
    q_it = rack_heat_from_load(utilisation, rack_params)
    rack_state = rack_energy_balance(q_it, rack_params)

    # 2. CDU — required duty = q_it (energy conservation); check achievable duty
    cdu_hx = cdu_transfer(
        rack_state.t_out_c, rack_state.m_dot, T_CHW_SUPPLY_DESIGN_C, cdu_params
    )
    cdu_bottleneck_w = max(0.0, q_it - cdu_hx.q_watts)

    # 3. Optional geothermal-absorption offset (reduces electrical chiller duty)
    if use_geothermal:
        abs_result = geothermal_absorption_offset(q_it, absorption_params)
        q_chiller = q_it - abs_result.offset_applied_w
        q_geothermal_offset_w = abs_result.offset_applied_w
    else:
        q_chiller = q_it
        q_geothermal_offset_w = 0.0

    # 4. Heat sink temperature depends on rejection route
    if rejection_mode == "seawater":
        heat_sink_c = seawater_params.t_seawater_supply_c
    else:
        # ASSUMPTION: approximate wet-bulb as ambient - 2 C in humid tropical air
        heat_sink_c = t_ambient_c - 2.0

    # 5. Chiller plant (electrical duty only — absorption duty handled separately)
    chiller_result = chiller_plant(q_chiller, T_CHW_SUPPLY_DESIGN_C, heat_sink_c, chiller_params)

    # 6. Heat rejection
    m_dot_condenser = chiller_result.q_cond_w / (CP_WATER * CONDENSER_DESIGN_RANGE_C)
    if rejection_mode == "seawater":
        sw_result = seawater_reject(chiller_result.t_cond_c, m_dot_condenser, seawater_params)
        q_reject_w = sw_result.q_watts
        water_makeup_kg_s = 0.0
    else:
        ct_result = cooling_tower_reject(chiller_result.q_cond_w, heat_sink_c, tower_params)
        q_reject_w = ct_result.q_reject_w
        water_makeup_kg_s = ct_result.water_makeup_kg_s

    # 7. Metrics
    pue = compute_pue(q_it, chiller_result.w_comp_w)
    wue = compute_wue(q_it, water_makeup_kg_s)

    exergy_cdu = hx_exergy_destroyed_w(q_it, rack_state.t_out_c, T_CHW_SUPPLY_DESIGN_C)
    exergy_chiller = chiller_exergy_destroyed_w(chiller_result.w_comp_w, chiller_params.eta_ii)
    exergy_reject = hx_exergy_destroyed_w(
        chiller_result.q_cond_w, chiller_result.t_cond_c, heat_sink_c
    )
    total_exergy_destroyed_w = exergy_cdu + exergy_chiller + exergy_reject

    return ChainResult(
        q_it_w=q_it,
        t_rack_return_c=rack_state.t_out_c,
        cdu_bottleneck_w=cdu_bottleneck_w,
        q_chiller_w=q_chiller,
        chiller_cop=chiller_result.cop_actual,
        chiller_cop_carnot=chiller_result.cop_carnot,
        t_cond_c=chiller_result.t_cond_c,
        rejection_mode=rejection_mode,
        q_reject_w=q_reject_w,
        water_makeup_kg_s=water_makeup_kg_s,
        used_geothermal=use_geothermal,
        q_geothermal_offset_w=q_geothermal_offset_w,
        pue=pue,
        wue_l_per_kwh=wue,
        total_exergy_destroyed_w=total_exergy_destroyed_w,
    )
