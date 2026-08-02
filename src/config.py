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
# UA is derived from a stated design-effectiveness target (0.85, typical for
# a well-designed brazed-plate HX in a liquid-cooling loop) at the default
# rack/secondary flow rates below, rather than an arbitrary guessed number.
# See src/models/heat_exchanger.py:ua_from_target_effectiveness.
# ASSUMPTION: still a design target, not a vendor-rated UA — replace with a
# real datasheet UA if you get one.
# ---------------------------------------------------------------------------
CDU_DESIGN_EFFECTIVENESS = 0.85


@dataclass(frozen=True)
class CDUParams:
    ua: float = 14865.0        # W/K, derived — see CDU_DESIGN_EFFECTIVENESS above
    m_dot_secondary: float = 2.0  # kg/s, chilled-water side flow


# ---------------------------------------------------------------------------
# Chiller plant — Carnot-referenced COP model x part-load curve
# Full-load COP: AHRI 550/590, as before (eta_ii=0.62).
# Part-load multiplier: quadratic fit to real constant-flow centrifugal
# chiller data (100/75/50/25% load COP = 5.612/6.418/6.677/5.182), source:
# Energy-Models.com chiller performance curve forum (client datasheet).
# Shows the classic "banana curve" — COP peaks near 50-60% PLR, falls off
# at both ends. Valid for PLR in [0.25, 1.0] (fit range); do not extrapolate
# below 0.25.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ChillerParams:
    eta_ii: float = 0.62
    t_cond_approach_c: float = 5.0  # approach temp above heat-rejection sink
    q_rated_w: float = 80_000.0     # rated full-load duty (matches RackParams max)
    plr_curve_c0: float = 0.50575
    plr_curve_c1: float = 2.12356
    plr_curve_c2: float = -1.64006


# ---------------------------------------------------------------------------
# Heat rejection: seawater HX (effectiveness-NTU) and cooling tower
# (evaporative, simplified Merkel-style water consumption estimate).
# Source: peer-reviewed Singapore Strait SST study (2002-2019) - coastal
# waters average 30-32 C, offshore 29-30 C; NOAA-derived long-term averages
# show a narrow annual band, ~27-28 C in Dec-Jan (Northeast Monsoon) up to
# ~29.5-30 C in Apr-Nov. Design point set at the long-term average; seasonal
# min/max included for later sensitivity sweeps.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SeawaterHXParams:
    # UA derived from the same 0.85 design-effectiveness target, evaluated at
    # full-load design conditions (T_evap=18C, T_seawater=29.5C, eta_II=0.62).
    # See ua_from_target_effectiveness — same caveat as CDUParams: a design
    # target, not a vendor-rated UA.
    ua: float = 69785.0       # W/K, derived — see comment above
    t_seawater_supply_c: float = 29.5
    t_seawater_min_c: float = 27.0   # Dec-Jan (Northeast Monsoon)
    t_seawater_max_c: float = 31.0   # Apr-Nov coastal peak
    m_dot_seawater: float = 5.0  # kg/s


@dataclass(frozen=True)
class CoolingTowerParams:
    approach_c: float = 4.0      # cold water temp above wet-bulb
    range_c: float = 5.5         # hot - cold water temp across tower
    # Evaporation: E = 0.00085 * flow * range(F) — standard CTI/industry
    # constant (Delta Cooling Towers, HVAC Engineering references), converted
    # to per-C here in code.
    # Drift: 0.001% of flow, typical for modern high-efficiency eliminators.
    # Blowdown: E / (COC - 1), COC=4 is a typical operating point (3-6 range).
    drift_fraction: float = 0.00001
    cycles_of_concentration: float = 4.0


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
