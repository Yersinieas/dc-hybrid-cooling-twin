import torch

from pinn.model import CoolingTwinPINN
from pinn.physics import cop_carnot_analytic, pue_from_cop
from pinn.train import physics_loss


def test_model_output_respects_physical_bounds():
    from pinn.model import RACK_SUPPLY_C, T_EVAP_DESIGN_C

    model = CoolingTwinPINN()
    x = torch.rand(16, 4)
    pred = model(x)
    pue, wue, cop, t_rack_return, t_cond, exergy = (
        pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3], pred[:, 4], pred[:, 5]
    )
    assert torch.all(pue >= 1.0)
    assert torch.all(wue >= 0.0)
    assert torch.all(cop >= 1.0)
    assert torch.all(t_rack_return >= RACK_SUPPLY_C)
    assert torch.all(t_cond >= T_EVAP_DESIGN_C)
    assert torch.all(exergy >= 0.0)


def test_cop_carnot_analytic_matches_hand_calc():
    t_ambient = torch.tensor([30.0])
    is_seawater = torch.tensor([1.0])
    cop_carnot = cop_carnot_analytic(t_ambient, is_seawater)
    # T_evap=18C=291.15K, T_cond=29.5+5=34.5C=307.65K
    expected = 291.15 / (307.65 - 291.15)
    assert torch.isclose(cop_carnot, torch.tensor([expected]), atol=1e-2)


def test_pue_from_cop_matches_metrics_definition():
    cop = torch.tensor([10.0])
    used_geo = torch.tensor([0.0])
    pue = pue_from_cop(cop, used_geo)
    # PUE = 1 + aux_fraction(0.05) + 1/COP, no geothermal offset
    assert torch.isclose(pue, torch.tensor([1.15]), atol=1e-3)


def test_physics_loss_penalises_inconsistent_prediction():
    # a prediction where PUE has no relation to COP should have high energy residual
    pred = torch.tensor([[2.0, 0.0, 8.0]])  # pue=2.0 inconsistent with cop=8.0
    t_ambient = torch.tensor([30.0])
    is_seawater = torch.tensor([1.0])
    used_geo = torch.tensor([0.0])
    loss, terms = physics_loss(pred, t_ambient, is_seawater, used_geo)
    assert terms["energy_residual"] > 0.01


def test_physics_loss_penalises_seawater_water_use():
    pred = torch.tensor([[1.1, 5.0, 8.0]])  # seawater branch predicting nonzero WUE
    t_ambient = torch.tensor([30.0])
    is_seawater = torch.tensor([1.0])
    used_geo = torch.tensor([0.0])
    _, terms = physics_loss(pred, t_ambient, is_seawater, used_geo)
    assert terms["seawater_wue_loss"] > 0.1
