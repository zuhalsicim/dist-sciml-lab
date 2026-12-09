"""Tests for chunked Dask Array and Dask Bag spectral sweep parity."""

from __future__ import annotations

from dist_sciml_lab.dask_sweep import run_dask_sweep_verification


def test_dask_array_and_bag_match_eager_numpy() -> None:
    res = run_dask_sweep_verification(seed=42)

    assert res.dask_array_energy_max_diff < 1e-12
    assert res.dask_array_spectrum_max_diff < 1e-12
    assert res.dask_bag_summary_max_diff < 1e-12
    assert res.dask_max_diff < 1e-12
    assert res.dissipation_monotonic_with_nu is True
    assert len(res.viscosities) == 6
