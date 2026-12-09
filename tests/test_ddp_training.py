"""Tests for multi-rank PyTorch DDP parity and failure-mode detection."""

from __future__ import annotations

import pytest

from dist_sciml_lab.ddp_training import run_ddp_verification


def test_ddp_parity_and_misconfigured_failure_mode() -> None:
    res = run_ddp_verification(world_size=2, epochs=24, global_batch_size=32, lr=3e-3, seed=42)

    assert res.max_rank_param_diff == 0.0
    assert res.ddp_single_val_mse_diff < 1e-4
    assert res.ddp_val_mse < 0.1 * res.initial_val_mse
    assert res.misconfigured_ddp_val_mse > 1.5 * res.ddp_val_mse
    assert res.misconfigured_degradation_ratio > 1.5


def test_ddp_rejects_indivisible_global_batch_size() -> None:
    with pytest.raises(ValueError, match="divisible"):
        run_ddp_verification(world_size=2, global_batch_size=15)
