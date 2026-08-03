import torch

from pikan.model import CoolingTwinPIKAN, ChebyKANLayer, RACK_SUPPLY_C, T_EVAP_DESIGN_C
from pinn.train import physics_loss


def test_chebykan_layer_output_shape():
    layer = ChebyKANLayer(input_dim=4, output_dim=8, degree=4)
    x = torch.rand(10, 4)
    out = layer(x)
    assert out.shape == (10, 8)


def test_pikan_output_respects_physical_bounds():
    model = CoolingTwinPIKAN()
    x = torch.rand(16, 4)
    pred = model(x)
    assert pred.shape == (16, 6)
    pue, wue, cop, t_rack_return, t_cond, exergy = (
        pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3], pred[:, 4], pred[:, 5]
    )
    assert torch.all(pue >= 1.0)
    assert torch.all(wue >= 0.0)
    assert torch.all(cop >= 1.0)
    assert torch.all(t_rack_return >= RACK_SUPPLY_C)
    assert torch.all(t_cond >= T_EVAP_DESIGN_C)
    assert torch.all(exergy >= 0.0)


def test_pikan_trains_with_shared_physics_loss():
    """Confirms pinn.train.physics_loss works unchanged against PIKAN output — architecture-agnostic by design."""
    torch.manual_seed(0)
    model = CoolingTwinPIKAN(hidden=8, degree=3, n_hidden_layers=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    x = torch.rand(32, 4)
    x[:, 2] = (x[:, 2] > 0.5).float()  # is_cooling_tower as an exact 0/1 flag
    t_ambient = torch.rand(32) * 13 + 24
    is_seawater = 1.0 - x[:, 2]
    used_geo = torch.zeros(32)

    pred_before = model(x)
    loss_before, _ = physics_loss(pred_before, t_ambient, is_seawater, used_geo)

    for _ in range(50):
        optimizer.zero_grad()
        pred = model(x)
        loss, _ = physics_loss(pred, t_ambient, is_seawater, used_geo)
        loss.backward()
        optimizer.step()

    pred_after = model(x)
    loss_after, _ = physics_loss(pred_after, t_ambient, is_seawater, used_geo)
    assert loss_after.item() < loss_before.item()
