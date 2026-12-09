"""Tests for local file-backed MLflow tracking and MlflowClient verification."""

from __future__ import annotations

from pathlib import Path

from dist_sciml_lab.mlflow_tracking import log_and_verify_experiment


def test_mlflow_roundtrip_params_metrics_and_artifacts(tmp_path: Path) -> None:
    res = log_and_verify_experiment(
        tracking_dir=tmp_path / "mlflow_store",
        experiment_name="unit-test-experiment",
        params={"seed": 42, "world_size": 2},
        metrics={
            "ddp_val_mse": 0.00125,
            "max_rank_param_diff": 0.0,
            "jax_sharded_max_diff": 1.2e-7,
            "dask_max_diff": 0.0,
        },
        artifact_payloads={
            "snapshot.json": {"status": "ok", "checks": [1, 2, 3]},
        },
    )

    assert res.roundtrip_ok is True
    assert res.params_verified == 2
    assert res.metrics_verified == 4
    assert res.artifacts_verified == ["snapshot.json"]
    assert res.run_id != ""
