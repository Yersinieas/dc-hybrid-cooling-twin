import math

import pytest

from src.models.chain import run_chain
from src.models.chiller_plant import chiller_plant
from src.models.heat_exchanger import counterflow_effectiveness, solve_hx
from src.config import ChillerParams


def test_rack_load_scales_with_utilisation():
    low = run_chain(utilisation=0.0, t_ambient_c=30.0)
    high = run_chain(utilisation=1.0, t_ambient_c=30.0)
    assert high.q_it_w > low.q_it_w


def test_pue_is_greater_than_one():
    result = run_chain(utilisation=0.7, t_ambient_c=30.0)
    assert result.pue > 1.0


def test_chiller_cop_bounded_by_carnot():
    result = chiller_plant(
        q_evap_w=100_000, t_evap_c=18.0, t_heat_sink_c=29.0, params=ChillerParams()
    )
    assert result.cop_actual < result.cop_carnot
    assert result.cop_actual > 0


def test_chiller_energy_balance():
    result = chiller_plant(
        q_evap_w=100_000, t_evap_c=18.0, t_heat_sink_c=29.0, params=ChillerParams()
    )
    assert math.isclose(result.q_cond_w, result.q_evap_w + result.w_comp_w, rel_tol=1e-9)


def test_hx_effectiveness_between_zero_and_one():
    for ntu in [0.1, 1.0, 5.0, 20.0]:
        for c_r in [0.0, 0.5, 1.0]:
            eps = counterflow_effectiveness(ntu, c_r)
            assert 0.0 <= eps <= 1.0 + 1e-9


def test_hx_energy_balance_consistent():
    result = solve_hx(
        ua=20000, m_dot_hot=1.5, m_dot_cold=2.0, t_hot_in_c=35.0, t_cold_in_c=18.0
    )
    # hot side must cool down, cold side must warm up
    assert result.t_hot_out_c < 35.0
    assert result.t_cold_out_c > 18.0


def test_geothermal_offset_reduces_chiller_duty():
    without_geo = run_chain(utilisation=0.6, t_ambient_c=30.0, use_geothermal=False)
    with_geo = run_chain(utilisation=0.6, t_ambient_c=30.0, use_geothermal=True)
    assert with_geo.q_chiller_w < without_geo.q_chiller_w
    assert with_geo.q_geothermal_offset_w > 0


def test_cooling_tower_consumes_water_seawater_does_not():
    tower = run_chain(utilisation=0.6, t_ambient_c=30.0, rejection_mode="cooling_tower")
    sea = run_chain(utilisation=0.6, t_ambient_c=30.0, rejection_mode="seawater")
    assert tower.water_makeup_kg_s > 0
    assert sea.water_makeup_kg_s == 0


def test_chiller_cop_peaks_at_partial_load():
    from src.models.chiller_plant import chiller_plant
    from src.config import ChillerParams

    full = chiller_plant(q_evap_w=80_000, t_evap_c=18.0, t_heat_sink_c=29.0, params=ChillerParams())
    half = chiller_plant(q_evap_w=40_000, t_evap_c=18.0, t_heat_sink_c=29.0, params=ChillerParams())
    assert half.cop_actual > full.cop_actual  # banana curve: 50% PLR beats 100%


def test_cooling_tower_water_balance_components_positive():
    from src.models.heat_rejection import cooling_tower_reject
    from src.config import CoolingTowerParams

    result = cooling_tower_reject(q_reject_w=100_000, t_wet_bulb_c=27.0, params=CoolingTowerParams())
    assert result.evaporation_kg_s > 0
    assert result.drift_kg_s > 0
    assert result.blowdown_kg_s > 0
    assert result.water_makeup_kg_s == (
        result.evaporation_kg_s + result.drift_kg_s + result.blowdown_kg_s
    )


def test_higher_ambient_hurts_cop():
    cool = run_chain(utilisation=0.6, t_ambient_c=24.0, rejection_mode="cooling_tower")
    hot = run_chain(utilisation=0.6, t_ambient_c=37.0, rejection_mode="cooling_tower")
    assert hot.chiller_cop < cool.chiller_cop
