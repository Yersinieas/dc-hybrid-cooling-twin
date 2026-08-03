"""
Train the PIKAN (Chebyshev-KAN) surrogate on the synthetic chain sweep.

Same loss as pinn/train.py (reused directly, not duplicated): data loss +
the three physics-loss terms (energy-balance, second-law, seawater-WUE).
Only the architecture differs — see pikan/model.py.

Run:  python -m pikan.train
"""
from pathlib import Path

import numpy as np
import torch

from pikan.model import CoolingTwinPIKAN
from pinn.data_utils import load_raw_dataframe, to_tensors
from pinn.train import TARGET_LABELS, Y_SCALE, physics_loss

CHECKPOINT_PATH = Path(__file__).resolve().parent / "checkpoints" / "model.pt"

torch.manual_seed(0)
np.random.seed(0)


def train(epochs: int = 5000, lr: float = 2e-3, physics_weight: float = 0.1, hidden: int = 16, degree: int = 4, n_hidden_layers: int = 2):
    x, y, t_ambient_raw, is_seawater, used_geo = to_tensors(load_raw_dataframe())

    n = x.shape[0]
    idx = torch.randperm(n)
    n_train = int(0.8 * n)
    train_idx, val_idx = idx[:n_train], idx[n_train:]

    model = CoolingTwinPIKAN(hidden=hidden, degree=degree, n_hidden_layers=n_hidden_layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    x_train, y_train = x[train_idx], y[train_idx]
    t_train, sw_train, geo_train = t_ambient_raw[train_idx], is_seawater[train_idx], used_geo[train_idx]
    x_val, y_val = x[val_idx], y[val_idx]
    t_val, sw_val, geo_val = t_ambient_raw[val_idx], is_seawater[val_idx], used_geo[val_idx]

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(x_train)

        data_loss = torch.mean(((pred - y_train) / Y_SCALE) ** 2)
        p_loss, p_terms = physics_loss(pred, t_train, sw_train, geo_train)
        loss = data_loss + physics_weight * p_loss

        loss.backward()
        optimizer.step()

        if epoch % 200 == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                val_pred = model(x_val)
                val_data_loss = torch.mean(((val_pred - y_val) / Y_SCALE) ** 2)
            print(
                f"epoch {epoch:5d}  train_data={data_loss.item():.5f}  "
                f"val_data={val_data_loss.item():.5f}  physics={p_loss.item():.5f}  "
                f"{p_terms}"
            )

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINT_PATH)
    print(f"Saved checkpoint to {CHECKPOINT_PATH}")

    model.eval()
    with torch.no_grad():
        val_pred = model(x_val)
    for i, label in enumerate(TARGET_LABELS):
        mae = torch.mean(torch.abs(val_pred[:, i] - y_val[:, i])).item()
        print(f"val MAE [{label}]: {mae:.4f}")

    return model


if __name__ == "__main__":
    train()
