"""
Plain MLP baseline: same architecture and output bounds as CoolingTwinPINN,
trained with data loss only (no physics-loss terms). Keeping the architecture
identical means any difference vs the PINN is attributable to the physics
loss, not to a different network.
"""
from pinn.model import CoolingTwinPINN


class PlainMLPBaseline(CoolingTwinPINN):
    """Identical to CoolingTwinPINN; trained without physics loss (see experiments/)."""
    pass
