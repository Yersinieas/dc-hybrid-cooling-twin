import numpy as np

from pinn.data_utils import add_label_noise, load_raw_dataframe, stratified_split


def test_stratified_split_covers_full_range_no_overlap():
    df = load_raw_dataframe()
    selected, remaining = stratified_split(df, frac=0.2, seed=0)

    assert len(selected) + len(remaining) == len(df)
    assert set(selected.index).isdisjoint(set(remaining.index))
    # sparse selection should still span close to the full utilisation range
    assert selected["utilisation"].min() < 0.2
    assert selected["utilisation"].max() > 0.8


def test_add_label_noise_keeps_wue_nonnegative():
    df = load_raw_dataframe()
    noisy = add_label_noise(df, pue_sigma=0.01, wue_sigma=0.5, seed=1)
    assert (noisy["wue_l_per_kwh"] >= 0).all()
    assert not np.allclose(noisy["pue"].values, df["pue"].values)
