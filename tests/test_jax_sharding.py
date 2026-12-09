"""Tests for 4-device JAX SPMD Mesh NamedSharding numerical equivalence."""

from __future__ import annotations

from dist_sciml_lab.jax_sharding import run_jax_sharding_verification


def test_jax_four_device_spmd_matches_single_device() -> None:
    res = run_jax_sharding_verification(grid_n=64, steps=12, seed=42)

    assert res.num_devices >= 4
    assert res.mesh_shape == (2, 2)
    assert res.num_addressable_shards == 4
    assert res.local_shard_shape == (32, 32)
    assert res.forward_max_abs_diff < 1e-6
    assert res.grad_max_abs_diff < 1e-6
    assert res.jax_sharded_max_diff < 1e-6
    assert res.final_energy > 0.0
