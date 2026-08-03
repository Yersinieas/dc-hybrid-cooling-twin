"""
PIKAN: Kolmogorov-Arnold Network variant of the cooling-twin surrogate.

Uses "ChebyKAN" — a simplified KAN variant that replaces the original KAN's
learnable B-splines (Liu et al. 2024) with a fixed Chebyshev polynomial
basis per edge. Trade-off: less flexible than B-splines, but far cheaper to
train (no grid extension/adaptation logic needed) and just as interpretable
— every edge's learned function is a small set of Chebyshev coefficients you
can plot directly. Appropriate for this problem: 4 inputs, smooth low-
dimensional physics, small dataset — the extra B-spline flexibility isn't
needed, and ChebyKAN trains in a comparable number of epochs to the MLP-
based PINN, which matters for the accuracy/convergence/interpretability
comparison this v3 step is for.

Core trick: for x in [-1, 1], the Chebyshev polynomial T_n(x) = cos(n *
arccos(x)). So each edge's activation function is just a learned linear
combination of cos(n * arccos(x)) for n = 0..degree — a KAN's "one learnable
1D function per edge" idea, implemented with the cheapest basis that still
represents smooth nonlinear functions well.

Same reuse pattern as pinn/model.py: physics loss (pinn/physics.py), data
utils, and Y_SCALE/TARGET_LABELS (pinn/train.py) are all architecture-
agnostic and shared unchanged between the PINN and this PIKAN.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import RackParams
from src.models.chain import T_CHW_SUPPLY_DESIGN_C

RACK_SUPPLY_C = RackParams().t_supply_target_c  # 25.0
T_EVAP_DESIGN_C = T_CHW_SUPPLY_DESIGN_C          # 18.0


class ChebyKANLayer(nn.Module):
    """One KAN layer: a learned 1D Chebyshev-polynomial function per (input, output) edge."""

    def __init__(self, input_dim: int, output_dim: int, degree: int = 4):
        super().__init__()
        self.degree = degree
        # one (degree+1)-length coefficient vector per edge
        self.cheby_coeffs = nn.Parameter(torch.empty(input_dim, output_dim, degree + 1))
        nn.init.normal_(self.cheby_coeffs, mean=0.0, std=1.0 / (input_dim * (degree + 1)))
        self.register_buffer("n", torch.arange(0, degree + 1, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.tanh(x)  # squash to the open interval (-1, 1) the basis needs
        x = x.unsqueeze(-1).expand(-1, -1, self.degree + 1)  # (batch, in_dim, degree+1)
        basis = torch.cos(self.n * torch.acos(x))  # T_n(x), (batch, in_dim, degree+1)
        return torch.einsum("bid,iod->bo", basis, self.cheby_coeffs)


class CoolingTwinPIKAN(nn.Module):
    def __init__(self, hidden: int = 16, degree: int = 4, n_hidden_layers: int = 2):
        super().__init__()
        layers = [ChebyKANLayer(4, hidden, degree)]
        for _ in range(n_hidden_layers - 1):
            layers.append(ChebyKANLayer(hidden, hidden, degree))
        self.trunk = nn.ModuleList(layers)

        self.pue_head = ChebyKANLayer(hidden, 1, degree)
        self.cop_head = ChebyKANLayer(hidden, 1, degree)
        self.wue_seawater_head = ChebyKANLayer(hidden, 1, degree)
        self.wue_tower_head = ChebyKANLayer(hidden, 1, degree)
        self.t_rack_return_head = ChebyKANLayer(hidden, 1, degree)
        self.t_cond_head = ChebyKANLayer(hidden, 1, degree)
        self.exergy_head = ChebyKANLayer(hidden, 1, degree)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.trunk:
            h = layer(h)

        pue = 1.0 + F.softplus(self.pue_head(h))
        cop = 1.0 + F.softplus(self.cop_head(h))

        is_cooling_tower = x[:, 2:3]
        wue_sw = F.softplus(self.wue_seawater_head(h))
        wue_tow = F.softplus(self.wue_tower_head(h))
        wue = is_cooling_tower * wue_tow + (1.0 - is_cooling_tower) * wue_sw

        t_rack_return = RACK_SUPPLY_C + F.softplus(self.t_rack_return_head(h))
        t_cond = T_EVAP_DESIGN_C + F.softplus(self.t_cond_head(h))
        exergy_kw = F.softplus(self.exergy_head(h))
        exergy = exergy_kw * 1000.0

        return torch.cat([pue, wue, cop, t_rack_return, t_cond, exergy], dim=1)
