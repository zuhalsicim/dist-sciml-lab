"""Unit tests for the 1D periodic viscous Burgers PDE solver."""

from __future__ import annotations

import numpy as np

from dist_sciml_lab.pde_data import (
    build_burgers_dataset,
    generate_initial_conditions,
    rollout_burgers,
)


def test_burgers_conserves_mean_and_dissipates_energy() -> None:
    u0 = generate_initial_conditions(num_samples=8, nx=64, seed=7)
    traj = rollout_burgers(u0, nu=0.05, dt=0.002, n_steps=100, save_every=10)
    assert traj.shape == (8, 11, 64)

    mean_start = np.mean(traj[:, 0, :], axis=-1)
    mean_end = np.mean(traj[:, -1, :], axis=-1)
    assert float(np.max(np.abs(mean_end - mean_start))) < 1e-12

    e_start = 0.5 * np.mean(traj[:, 0, :] ** 2, axis=-1)
    e_end = 0.5 * np.mean(traj[:, -1, :] ** 2, axis=-1)
    assert np.all(e_end < e_start)


def test_build_burgers_dataset_is_deterministic() -> None:
    ds_a = build_burgers_dataset(n_train=16, n_val=8, seed=123)
    ds_b = build_burgers_dataset(n_train=16, n_val=8, seed=123)
    for key in ("x_train", "y_train", "x_val", "y_val"):
        assert ds_a[key].dtype == np.float32
        assert np.array_equal(ds_a[key], ds_b[key])
    assert ds_a["x_train"].shape == (16, 64)
    assert ds_a["x_val"].shape == (8, 64)
