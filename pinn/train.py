"""
Train the cooling-twin PINN on the synthetic chain sweep.

Loss = data loss (MSE against src/simulate.py ground truth) + physics loss:
  1. energy-balance consistency: predicted PUE must match the analytic
     PUE-from-COP relation (pinn.physics.pue_from_cop)
  2. second-law bound: predicted COP must not exceed COP_carnot (hinge loss)
  3. structural: predicted WUE must be ~0 for the seawater branch (closed
     loop, no evaporation)

Run:  python -m pinn.train
"""
from pathlib import Path

import numpy as np
import torch

from pinn.model import CoolingTwinPINN
from pinn.physics import cop_carnot_analytic, pue_from_cop
from pinn.data_utils import load_raw_dataframe, to_tensors

CHECKPOINT_PATH = Path(__file__).resolve().parent / "checkpoints" / "model.pt"

PHYSICS_WEIGHT_ENERGY = 1.0
PHYSICS_WEIGHT_SECOND_LAW = 1.0
PHYSICS_WEIGHT_SEAWATER_WUE = 1.0

# target order: [pue, wue_l_per_kwh, chiller_cop, t_rack_return_c, t_cond_c,
# total_exergy_destroyed_w] — scales chosen from data_utils/simulate.py ranges
# (PUE ~1.1-1.2, COP ~5-20, WUE ~0-10, temps ~25-40C, exergy ~1.5-11kW).
Y_SCALE = torch.tensor([1.0, 10.0, 10.0, 10.0, 10.0, 5000.0])
TARGET_LABELS = ["pue", "wue_l_per_kwh", "chiller_cop", "t_rack_return_c", "t_cond_c", "total_exergy_destroyed_w"]

torch.manual_seed(0)
np.random.seed(0)


def load_dataset():
    return to_tensors(load_raw_dataframe())


def physics_loss(pred, t_ambient_raw, is_seawater, used_geo):
    pue_pred, wue_pred, cop_pred = pred[:, 0], pred[:, 1], pred[:, 2]

    # 1. energy-balance consistency
    pue_expected = pue_from_cop(cop_pred, used_geo)
    energy_residual = torch.mean((pue_pred - pue_expected) ** 2)

    # 2. second-law bound: COP <= COP_carnot (hinge, only penalise violation)
    cop_carnot = cop_carnot_analytic(t_ambient_raw, is_seawater)
    second_law_violation = torch.relu(cop_pred - cop_carnot)
    second_law_loss = torch.mean(second_law_violation ** 2)

    # 3. seawater branch must not consume water
    seawater_wue_violation = is_seawater * wue_pred
    seawater_wue_loss = torch.mean(seawater_wue_violation ** 2)

    total = (
        PHYSICS_WEIGHT_ENERGY * energy_residual
        + PHYSICS_WEIGHT_SECOND_LAW * second_law_loss
        + PHYSICS_WEIGHT_SEAWATER_WUE * seawater_wue_loss
    )
    return total, {
        "energy_residual": energy_residual.item(),
        "second_law_loss": second_law_loss.item(),
        "seawater_wue_loss": seawater_wue_loss.item(),
    }


def train(epochs: int = 5000, lr: float = 2e-3, physics_weight: float = 0.1, hidden: int = 48, n_hidden_layers: int = 4):
    x, y, t_ambient_raw, is_seawater, used_geo = load_dataset()

    n = x.shape[0]
    idx = torch.randperm(n)
    n_train = int(0.8 * n)
    train_idx, val_idx = idx[:n_train], idx[n_train:]

    model = CoolingTwinPINN(hidden=hidden, n_hidden_layers=n_hidden_layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    x_train, y_train = x[train_idx], y[train_idx]
    t_train, sw_train, geo_train = t_ambient_raw[train_idx], is_seawater[train_idx], used_geo[train_idx]
    x_val, y_val = x[val_idx], y[val_idx]
    t_val, sw_val, geo_val = t_ambient_raw[val_idx], is_seawater[val_idx], used_geo[val_idx]

    # normalise targets for stable training — see module-level Y_SCALE comment
    y_scale = Y_SCALE

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(x_train)

        data_loss = torch.mean(((pred - y_train) / y_scale) ** 2)
        p_loss, p_terms = physics_loss(pred, t_train, sw_train, geo_train)
        loss = data_loss + physics_weight * p_loss

        loss.backward()
        optimizer.step()

        if epoch % 200 == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                val_pred = model(x_val)
                val_data_loss = torch.mean(((val_pred - y_val) / y_scale) ** 2)
            print(
                f"epoch {epoch:5d}  train_data={data_loss.item():.5f}  "
                f"val_data={val_data_loss.item():.5f}  physics={p_loss.item():.5f}  "
                f"{p_terms}"
            )

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINT_PATH)
    print(f"Saved checkpoint to {CHECKPOINT_PATH}")

    # final validation summary (unnormalised, human-readable)
    model.eval()
    with torch.no_grad():
        val_pred = model(x_val)
    labels = TARGET_LABELS
    for i, label in enumerate(labels):
        mae = torch.mean(torch.abs(val_pred[:, i] - y_val[:, i])).item()
        print(f"val MAE [{label}]: {mae:.4f}")

    return model


if __name__ == "__main__":
    train()
