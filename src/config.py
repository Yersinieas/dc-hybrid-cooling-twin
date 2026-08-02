"""
Physical constants and Singapore-specific parameter ranges for the hybrid
cooling chain. Every assumption is flagged and sourced (or marked as a
placeholder) so it's easy to tell what needs tightening with real data.
"""
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Fluid properties (water / water-glycol, room temperature range)
# ASSUMPTION: constant properties over the operating range (20-45 C). Fine
# for v1; revisit if you push into wider temperature swings.
# ---------------------------------------------------------------------------
CP_WATER = 4186.0       # J / (kg K)
RHO_WATER = 997.0       # kg / m3
H_FG_WATER = 2.257e6    # J / kg, latent heat of vaporisation at ~100 C (cooling tower approx)

T0_KELVIN_OFFSET = 273.15


def c_to_k(t_celsius: float) -> float:
    return t_celsius + T0_KELVIN_OFFSET


# ---------------------------------------------------------------------------
# Singapore ambient envelope
# Source: SS 697:2023 product listing - "average temperature hovers around
# 30 C, typical range 24-31 C, can be as high as 37 C; average RH ~84%,
# typically 60-90%+".
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AmbientEnvelope:
    t_typical_c: float = 30.0
    t_min_c: float = 24.0
    t_max_c: float = 31.0
    t_extreme_c: float = 37.0
    rh_typical_pct: float = 84.0
    rh_min_pct: float = 60.0
    rh_max_pct: float = 90.0


SG_AMBIENT = AmbientEnvelope()

# Dead-state / reference temperature for exergy calculations.
# ASSUMPTION: use SG typical ambient as T0. Revisit per ISO exergy convention
# if you want a fixed reference (e.g. 298.15 K) instead of a floating one.
T0_C = SG_AMBIENT.t_typical_c


# ---------------------------------------------------------------------------
# SS 697:2023 tropical operating envelope for IT equipment
# Source: energy-efficiency press material - equipment must operate safely
# up to 35 C; 2-5% cooling energy saving per 1 C increase in DC operating
# temperature.
# ---------------------------------------------------------------------------
SS697_MAX_IT_INLET_C = 35.0
SS697_SAVING_PER_DEGREE_LOW = 0.02   # 2%
SS697_SAVING_PER_DEGREE_HIGH = 0.05  # 5%


# ---------------------------------------------------------------------------
# IT rack / liquid cooling loop
# ASSUMPTION placeholders - replace with actual CDU/rack datasheet values.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RackParams:
    m_dot_coolant: float = 1.2      # kg/s, per rack, direct-to-chip loop
    t_supply_target_c: float = 25.0  # coolant supply temp to cold plates
    max_rack_power_kw: float = 80.0  # kW thermal design power per rack


# ---------------------------------------------------------------------------
# CDU (secondary loop liquid-liquid HX) — effectiveness-NTU model
# ASSUMPTION: fixed UA; in reality UA depends on flow rates on both sides.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CDUParams:
    ua: float = 15000.0        # W/K, placeholder overall UA
    m_dot_secondary: float = 2.0  # kg/s, chilled-water side flow


# ---------------------------------------------------------------------------
# Chiller plant — Carnot-referenced COP model
# COP_actual = eta_II * COP_carnot(T_evap, T_cond)
# ASSUMPTION: eta_II ~0.4-0.55 is typical for large centrifugal chillers;
# using 0.45 as a conservative placeholder (MHI GART-series chillers used in
# SP's Marina Bay DCS report improved COP/IPLV vs older units — tune this
# against a real datasheet when available).
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ChillerParams:
    eta_ii: float = 0.45
    t_cond_approach_c: float = 5.0  # approach temp above heat-rejection sink


# ---------------------------------------------------------------------------
# Heat rejection: seawater HX (effectiveness-NTU) and cooling tower
# (evaporative, simplified Merkel-style water consumption estimate).
# ASSUMPTION: SG coastal seawater supply temp ~28-30 C typical, no strong
# seasonal swing (tropical). Verify against NEA/MPA records if precision
# matters for your FYP.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SeawaterHXParams:
    ua: float = 40000.0       # W/K, placeholder
    t_seawater_supply_c: float = 29.0
    m_dot_seawater: float = 5.0  # kg/s


@dataclass(frozen=True)
class CoolingTowerParams:
    approach_c: float = 4.0      # cold water temp above wet-bulb
    range_c: float = 5.5         # hot - cold water temp across tower
    evap_fraction_of_range: float = 0.01  # ASSUMPTION: ~1% of circulated
    # water evaporates per deg C of range (standard rule-of-thumb approx.)


# ---------------------------------------------------------------------------
# Geothermal-driven absorption chiller (Sembawang scenario)
# Source: NTU/TUMCREATE/Surbana Jurong boreholes measured up to 122 C at
# 1.76 km (Sembawang) vs 70 C at 1.12 km (Admiralty). Single-stage LiBr
# absorption chillers typically need ~90 C generator hot water; COP ~ 0.7.
# ASSUMPTION: treat this as a future/optional branch, sized as a fraction of
# total chilled-water demand it can offset.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GeothermalAbsorptionParams:
    t_generator_c: float = 90.0   # driving hot-water temp delivered to chiller
    cop_absorption: float = 0.7   # single-stage LiBr, placeholder
    max_offset_fraction: float = 0.3  # fraction of chilled-water load it can serve
