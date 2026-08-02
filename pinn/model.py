"""
Small MLP surrogate: predicts [pue, wue_l_per_kwh, chiller_cop] from
[utilisation, t_ambient_c (normalised), is_cooling_tower, used_geothermal].

WUE uses two separate output heads (one per rejection_mode), selected by the
is_cooling_tower input flag, instead of one shared head. Reason: the
seawater "WUE ~= 0" physics constraint (pinn/physics.py) only ever touches
seawater rows, but with a single shared WUE head its gradient still updated
the same weights used for cooling-tower predictions — pulling tower WUE
toward zero too (see experiments/baseline_vs_pinn_low_data.md for the
measured effect: cooling-tower WUE MAE was ~1.2 instead of ~0.1-0.2).

With separate heads, wue = is_cooling_tower * wue_tower_head + (1 -
is_cooling_tower) * wue_seawater_head. Since is_cooling_tower is an exact
0/1 input flag (not learned), this multiplier is exactly zero for the
non-active branch on every row, so d(loss)/d(inactive head's weights) = 0
by construction — no tuning, no residual leakage. PUE and COP keep one
shared head each, since nothing in the physics loss singles out one branch
for those two outputs.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)

        pue = 1.0 + F.softplus(self.pue_head(h))  # PUE >= 1 by construction
        cop = 1.0 + F.softplus(self.cop_head(h))   # COP >= 1 by construction

        is_cooling_tower = x[:, 2:3]  # exact 0/1 flag, see pinn/data_utils.py
        wue_sw = F.softplus(self.wue_seawater_head(h))
        wue_tow = F.softplus(self.wue_tower_head(h))
        wue = is_cooling_tower * wue_tow + (1.0 - is_cooling_tower) * wue_sw

        return torch.cat([pue, wue, cop], dim=1)
