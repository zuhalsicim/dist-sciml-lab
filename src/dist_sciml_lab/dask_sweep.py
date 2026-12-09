"""Chunked Dask Array and Dask Bag parameter sweep and spectral diagnostics."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import dask
import dask.array as da
import dask.bag as db
import numpy as np

from dist_sciml_lab.pde_data import generate_initial_conditions, rollout_burgers


@dataclass(frozen=True)
class DaskSweepResult:
    viscosities: list[float]
    num_initial_conditions: int
    num_snapshots: int
    nx: int
    dask_array_energy_max_diff: float
    dask_array_spectrum_max_diff: float
    dask_bag_summary_max_diff: float
    dask_max_diff: float
    energy_dissipation_by_nu: dict[str, float]
    dissipation_monotonic_with_nu: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _summarize_viscosity_record(record: dict[str, object]) -> dict[str, float]:
    nu = float(record["nu"])
    traj = np.asarray(record["trajectory"], dtype=np.float64)
    e0 = float(0.5 * np.mean(traj[:, 0, :] ** 2))
    ef = float(0.5 * np.mean(traj[:, -1, :] ** 2))
    dissipation = (e0 - ef) / max(e0, 1e-12)

    nx = traj.shape[-1]
    fft_vals = np.fft.rfft(traj[:, -1, :], axis=-1)
    power = np.mean(np.abs(fft_vals) ** 2, axis=0) / (nx * nx)
    modes = np.arange(power.shape[0], dtype=np.float64)
    centroid = float(np.sum(modes * power) / max(float(np.sum(power)), 1e-12))

    return {
        "nu": nu,
        "initial_energy": e0,
        "final_energy": ef,
        "dissipation_fraction": float(dissipation),
        "spectral_centroid": centroid,
    }


def run_dask_sweep_verification(
    *,
    viscosities: tuple[float, ...] = (0.02, 0.04, 0.06, 0.08, 0.10, 0.12),
    num_initial_conditions: int = 8,
    nx: int = 64,
    dt: float = 0.002,
    n_steps: int = 100,
    save_every: int = 2,
    seed: int = 42,
) -> DaskSweepResult:
    """Compute out-of-core Dask Array & Bag PDE diagnostics and verify NumPy parity."""
    u0 = generate_initial_conditions(num_initial_conditions, nx=nx, seed=seed)
    trajectories = np.stack(
        [
            rollout_burgers(u0, nu=nu, dt=dt, n_steps=n_steps, save_every=save_every)
            for nu in viscosities
        ],
        axis=0,
    )
    # Shape: (n_nu, n_ic, n_snapshots, nx)
    n_snapshots = trajectories.shape[2]

    # Eager NumPy reference
    np_energy = 0.5 * np.mean(trajectories**2, axis=(1, 3))
    np_fft = np.fft.rfft(trajectories[:, :, -1, :], axis=-1)
    np_spectrum = np.mean(np.abs(np_fft) ** 2, axis=1) / (nx * nx)

    # Chunked Dask Array computation (spatial axis stays unchunked for FFT)
    darr = da.from_array(trajectories, chunks=(2, 4, n_snapshots, nx))
    da_energy_expr = 0.5 * da.mean(darr**2, axis=(1, 3))
    da_fft_expr = da.fft.rfft(darr[:, :, -1, :], axis=-1)
    da_spectrum_expr = da.mean(da.abs(da_fft_expr) ** 2, axis=1) / (nx * nx)

    da_energy, da_spectrum = dask.compute(
        da_energy_expr,
        da_spectrum_expr,
        scheduler="threads",
    )

    energy_max_diff = float(np.max(np.abs(da_energy - np_energy)))
    spectrum_max_diff = float(np.max(np.abs(da_spectrum - np_spectrum)))

    # Parallel Dask Bag sweep summary
    records = [
        {"nu": float(nu), "trajectory": trajectories[idx]}
        for idx, nu in enumerate(viscosities)
    ]
    eager_summaries = [_summarize_viscosity_record(rec) for rec in records]
    bag = db.from_sequence(records, npartitions=min(4, len(records)))
    bag_summaries = bag.map(_summarize_viscosity_record).compute(scheduler="threads")

    bag_max_diff = 0.0
    for eager_row, bag_row in zip(eager_summaries, bag_summaries, strict=True):
        for key in ("initial_energy", "final_energy", "dissipation_fraction", "spectral_centroid"):
            diff = abs(eager_row[key] - bag_row[key])
            if diff > bag_max_diff:
                bag_max_diff = diff

    dissipation_map = {
        f"{row['nu']:.2f}": round(row["dissipation_fraction"], 8) for row in bag_summaries
    }
    dissipation_values = [row["dissipation_fraction"] for row in bag_summaries]
    monotonic = all(
        dissipation_values[i] < dissipation_values[i + 1]
        for i in range(len(dissipation_values) - 1)
    )

    return DaskSweepResult(
        viscosities=[float(v) for v in viscosities],
        num_initial_conditions=num_initial_conditions,
        num_snapshots=n_snapshots,
        nx=nx,
        dask_array_energy_max_diff=energy_max_diff,
        dask_array_spectrum_max_diff=spectrum_max_diff,
        dask_bag_summary_max_diff=float(bag_max_diff),
        dask_max_diff=max(energy_max_diff, spectrum_max_diff, float(bag_max_diff)),
        energy_dissipation_by_nu=dissipation_map,
        dissipation_monotonic_with_nu=monotonic,
    )
