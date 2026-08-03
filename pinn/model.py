"""
MLP surrogate: predicts [pue, wue_l_per_kwh, chiller_cop, t_rack_return_c,
t_cond_c, total_exergy_destroyed_w] from [utilisation, t_ambient_c
(normalised), is_cooling_tower, used_geothermal].

v2 roadmap scope: temperatures, flows, and exergy in addition to PUE/WUE —
this file adds t_rack_return_c, t_cond_c, and total_exergy_destroyed_w
(three of the six ChainResult fields most useful as standalone predictions;
flows are implied by these and the fixed design flow rates in
src/config.py, so not separately predicted here).

WUE still uses two separate output heads (one per rejection_mode), selected
by the is_cooling_tower input flag, instead of one shared head. Reason: the
seawater "WUE ~= 0" physics constraint (pinn/physics.py) only ever touches
seawater rows, but with a single shared WUE head its gradient still updated
the same weights used for cooling-tower predictions — pulling tower WUE
toward zero too (see experiments/baseline_vs_pinn_low_data.md for the
measured effect). Since is_cooling_tower is an exact 0/1 input flag (not
learned), the inactive head's gradient is exactly zero by construction.

Physical bounds are baked into each head's activation rather than learned:
PUE >= 1, WUE >= 0, COP >= 1, t_rack_return_c >= rack coolant supply temp
(25 C), t_cond_c >= chiller evaporator design temp (18 C — condenser must
run hotter than evaporator), exergy destruction >= 0 (second law).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import RackParams
from src.models.chain import T_CHW_SUPPLY_DESIGN_C

RACK_SUPPLY_C = RackParams().t_supply_target_c  # 25.0, rack coolant supply set point
T_EVAP_DESIGN_C = T_CHW_SUPPLY_DESIGN_C          # 18.0, chiller evaporator design temp


class CoolingTwinPINN(nn.Module):
    def __init__(self, hidden: int = 32, n_hidden_layers: int = 3):
        super().__init__()
        trunk = [nn.Linear(4, hidden), nn.Tanh()]
        for _ in range(n_hidden_layers - 1):
            trunk += [nn.Linear(hidden, hidden), nn.Tanh()]
        self.trunk = nn.Sequential(*trunk)

        self.pue_head = nn.Linear(hidden, 1)
        self.cop_head = nn.Linear(hidden, 1)
        self.wue_seawater_head = nn.Linear(hidden, 1)
        self.wue_tower_head = nn.Linear(hidden, 1)
        self.t_rack_return_head = nn.Linear(hidden, 1)
        self.t_cond_head = nn.Linear(hidden, 1)
        self.exergy_head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)

        pue = 1.0 + F.softplus(self.pue_head(h))  # PUE >= 1
        cop = 1.0 + F.softplus(self.cop_head(h))   # COP >= 1

        is_cooling_tower = x[:, 2:3]  # exact 0/1 flag, see pinn/data_utils.py
        wue_sw = F.softplus(self.wue_seawater_head(h))
        wue_tow = F.softplus(self.wue_tower_head(h))
        wue = is_cooling_tower * wue_tow + (1.0 - is_cooling_tower) * wue_sw

        t_rack_return = RACK_SUPPLY_C + F.softplus(self.t_rack_return_head(h))
        t_cond = T_EVAP_DESIGN_C + F.softplus(self.t_cond_head(h))
        # exergy head predicts kW internally, rescaled to W on output — a
        # freshly-initialized small head can't reach raw-Watts magnitudes
        # (thousands) without many extra epochs; kW keeps it in a normal
        # output range. See pinn/train.py Y_SCALE comment for the same idea
        # applied to the loss normalisation.
        exergy_kw = F.softplus(self.exergy_head(h))
        exergy = exergy_kw * 1000.0

        return torch.cat([pue, wue, cop, t_rack_return, t_cond, exergy], dim=1)
