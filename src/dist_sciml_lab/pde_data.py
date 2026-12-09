"""Deterministic 1D periodic viscous Burgers PDE solver and dataset builder."""

from __future__ import annotations

import numpy as np


def generate_initial_conditions(
    num_samples: int,
    nx: int = 64,
    seed: int = 42,
    max_mode: int = 4,
) -> np.ndarray:
    """Sample smooth, zero-mean periodic initial fields on [0, 2*pi)."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 2.0 * np.pi, nx, endpoint=False, dtype=np.float64)
    u0 = np.zeros((num_samples, nx), dtype=np.float64)
    for k in range(1, max_mode + 1):
        amp = rng.normal(0.0, 1.0 / k, size=(num_samples, 1))
        phase = rng.uniform(0.0, 2.0 * np.pi, size=(num_samples, 1))
        u0 += amp * np.sin(k * x[None, :] + phase)
    u0 -= np.mean(u0, axis=-1, keepdims=True)
    peak = np.max(np.abs(u0), axis=-1, keepdims=True)
    peak = np.where(peak > 1e-12, peak, 1.0)
    scale = rng.uniform(0.45, 0.90, size=(num_samples, 1))
    return u0 * (scale / peak)


def burgers_rhs(u: np.ndarray, dx: float, nu: float) -> np.ndarray:
    """Conservative periodic finite-difference RHS for u_t + (0.5 u^2)_x = nu u_xx."""
    flux = 0.5 * u * u
    advection = -(np.roll(flux, -1, axis=-1) - np.roll(flux, 1, axis=-1)) / (2.0 * dx)
    diffusion = nu * (np.roll(u, -1, axis=-1) - 2.0 * u + np.roll(u, 1, axis=-1)) / (dx * dx)
    return advection + diffusion


def step_burgers_rk4(u: np.ndarray, dx: float, dt: float, nu: float) -> np.ndarray:
    """Advance one 4th-order Runge-Kutta step of the 1D periodic viscous Burgers PDE."""
    k1 = burgers_rhs(u, dx, nu)
    k2 = burgers_rhs(u + 0.5 * dt * k1, dx, nu)
    k3 = burgers_rhs(u + 0.5 * dt * k2, dx, nu)
    k4 = burgers_rhs(u + dt * k3, dx, nu)
    return u + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rollout_burgers(
    u0: np.ndarray,
    nu: float = 0.05,
    dt: float = 0.002,
    n_steps: int = 100,
    save_every: int = 1,
) -> np.ndarray:
    """Integrate a batch of 1D periodic Burgers states and return saved trajectories."""
    u = np.asarray(u0, dtype=np.float64).copy()
    nx = u.shape[-1]
    dx = (2.0 * np.pi) / nx
    snapshots = [u.copy()]
    for step in range(1, n_steps + 1):
        u = step_burgers_rk4(u, dx=dx, dt=dt, nu=nu)
        if step % save_every == 0:
            snapshots.append(u.copy())
    return np.stack(snapshots, axis=-2)


def build_burgers_dataset(
    n_train: int = 256,
    n_val: int = 64,
    nx: int = 64,
    nu: float = 0.05,
    dt: float = 0.002,
    n_steps: int = 100,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Build train/validation pairs (u(x, 0), u(x, T)) for neural PDE surrogate training."""
    u0_all = generate_initial_conditions(n_train + n_val, nx=nx, seed=seed)
    traj_all = rollout_burgers(u0_all, nu=nu, dt=dt, n_steps=n_steps, save_every=n_steps)
    u_start = traj_all[:, 0, :].astype(np.float32)
    u_end = traj_all[:, -1, :].astype(np.float32)
    return {
        "x_train": u_start[:n_train],
        "y_train": u_end[:n_train],
        "x_val": u_start[n_train:],
        "y_val": u_end[n_train:],
    }
