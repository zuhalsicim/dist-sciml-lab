"""End-to-end verification CLI across PyTorch DDP, JAX sharding, Dask, and MLflow."""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from dist_sciml_lab import configure_runtime_env

configure_runtime_env(4)

from dist_sciml_lab.dask_sweep import run_dask_sweep_verification  # noqa: E402
from dist_sciml_lab.ddp_training import run_ddp_verification  # noqa: E402
from dist_sciml_lab.jax_sharding import run_jax_sharding_verification  # noqa: E402
from dist_sciml_lab.mlflow_tracking import log_and_verify_experiment  # noqa: E402


def build_dispatch_manifest(
    *,
    generated_at_utc: str,
    experiment_name: str,
    mlflow_run_id: str,
    verification_metrics: dict[str, float],
) -> dict[str, object]:
    """Build the JSON dispatch manifest shared with go-dispatcher."""
    return {
        "schema_version": "1.0",
        "generated_at_utc": generated_at_utc,
        "experiment_name": experiment_name,
        "mlflow_run_id": mlflow_run_id,
        "verification_metrics": verification_metrics,
        "jobs": [
            {
                "id": "stage-01-ddp-burgers",
                "stage": "ddp",
                "priority": 1,
                "max_retries": 2,
                "timeout_ms": 30000,
                "parameters": {"backend": "gloo", "world_size": 2, "epochs": 24},
            },
            {
                "id": "stage-02-jax-spmd-stencil",
                "stage": "jax_sharding",
                "priority": 2,
                "max_retries": 2,
                "timeout_ms": 15000,
                "parameters": {"mesh": [2, 2], "grid": [64, 64], "steps": 12},
            },
            {
                "id": "stage-03-dask-spectral-sweep",
                "stage": "dask_sweep",
                "priority": 3,
                "max_retries": 2,
                "timeout_ms": 15000,
                "parameters": {"viscosities": 6, "initial_conditions": 8},
            },
            {
                "id": "stage-04-mlflow-roundtrip",
                "stage": "mlflow_verify",
                "priority": 4,
                "max_retries": 1,
                "timeout_ms": 10000,
                "parameters": {"run_id": mlflow_run_id},
            },
        ],
    }


def run_all_verifications(
    *,
    output_dir: Path | None = None,
    tracking_dir: Path | None = None,
    seed: int = 42,
) -> dict[str, object]:
    """Execute all scientific verification checks and persist summary/manifest JSON."""
    ddp_res = run_ddp_verification(seed=seed)
    jax_res = run_jax_sharding_verification(seed=seed)
    dask_res = run_dask_sweep_verification(seed=seed)

    experiment_name = "dist-sciml-lab-verification"
    generated_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    metrics = {
        "initial_val_mse": ddp_res.initial_val_mse,
        "single_val_mse": ddp_res.single_val_mse,
        "ddp_val_mse": ddp_res.ddp_val_mse,
        "ddp_single_val_mse_diff": ddp_res.ddp_single_val_mse_diff,
        "max_rank_param_diff": ddp_res.max_rank_param_diff,
        "misconfigured_ddp_val_mse": ddp_res.misconfigured_ddp_val_mse,
        "misconfigured_degradation_ratio": ddp_res.misconfigured_degradation_ratio,
        "jax_forward_max_diff": jax_res.forward_max_abs_diff,
        "jax_grad_max_diff": jax_res.grad_max_abs_diff,
        "jax_sharded_max_diff": jax_res.jax_sharded_max_diff,
        "dask_array_energy_max_diff": dask_res.dask_array_energy_max_diff,
        "dask_array_spectrum_max_diff": dask_res.dask_array_spectrum_max_diff,
        "dask_bag_summary_max_diff": dask_res.dask_bag_summary_max_diff,
        "dask_max_diff": dask_res.dask_max_diff,
    }

    params = {
        "seed": seed,
        "ddp_world_size": ddp_res.world_size,
        "ddp_epochs": ddp_res.epochs,
        "ddp_global_batch_size": ddp_res.global_batch_size,
        "ddp_learning_rate": ddp_res.learning_rate,
        "jax_num_devices": jax_res.num_devices,
        "jax_mesh_shape": "2x2",
        "dask_num_viscosities": len(dask_res.viscosities),
    }

    pre_summary = {
        "ddp": ddp_res.to_dict(),
        "jax_sharding": jax_res.to_dict(),
        "dask_sweep": dask_res.to_dict(),
    }

    if tracking_dir is None:
        with tempfile.TemporaryDirectory() as tmp_tracking:
            mlflow_res = log_and_verify_experiment(
                tracking_dir=Path(tmp_tracking),
                experiment_name=experiment_name,
                params=params,
                metrics=metrics,
                artifact_payloads={"verification_snapshot.json": pre_summary},
            )
    else:
        mlflow_res = log_and_verify_experiment(
            tracking_dir=tracking_dir,
            experiment_name=experiment_name,
            params=params,
            metrics=metrics,
            artifact_payloads={"verification_snapshot.json": pre_summary},
        )

    gates = {
        "ddp_rank_param_parity_exact": ddp_res.max_rank_param_diff == 0.0,
        "ddp_matches_single_process": ddp_res.ddp_single_val_mse_diff < 1e-4,
        "ddp_converged_well_below_initial": ddp_res.ddp_val_mse < 0.1 * ddp_res.initial_val_mse,
        "ddp_failure_mode_degrades_mse": (
            ddp_res.misconfigured_ddp_val_mse > 1.5 * ddp_res.ddp_val_mse
        ),
        "jax_four_devices_active": jax_res.num_devices >= 4 and jax_res.num_addressable_shards == 4,
        "jax_sharded_numerical_parity": jax_res.jax_sharded_max_diff < 1e-6,
        "dask_numpy_numerical_parity": dask_res.dask_max_diff < 1e-12,
        "dask_dissipation_monotonic": dask_res.dissipation_monotonic_with_nu,
        "mlflow_roundtrip_verified": mlflow_res.roundtrip_ok,
    }

    summary: dict[str, object] = {
        "schema_version": "1.0",
        "generated_at_utc": generated_at,
        "experiment_name": experiment_name,
        "all_gates_passed": all(gates.values()),
        "gates": gates,
        "ddp": ddp_res.to_dict(),
        "jax_sharding": jax_res.to_dict(),
        "dask_sweep": dask_res.to_dict(),
        "mlflow": {
            "experiment_name": mlflow_res.experiment_name,
            "run_id": mlflow_res.run_id,
            "params_verified": mlflow_res.params_verified,
            "metrics_verified": mlflow_res.metrics_verified,
            "artifacts_verified": mlflow_res.artifacts_verified,
            "roundtrip_ok": mlflow_res.roundtrip_ok,
        },
    }

    manifest = build_dispatch_manifest(
        generated_at_utc=generated_at,
        experiment_name=experiment_name,
        mlflow_run_id=mlflow_res.run_id,
        verification_metrics={
            "ddp_val_mse": ddp_res.ddp_val_mse,
            "max_rank_param_diff": ddp_res.max_rank_param_diff,
            "jax_sharded_max_diff": jax_res.jax_sharded_max_diff,
            "dask_max_diff": dask_res.dask_max_diff,
        },
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "verification_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        (output_dir / "dispatch_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    if not summary["all_gates_passed"]:
        failed = [name for name, ok in gates.items() if not ok]
        raise RuntimeError(f"Verification gates failed: {failed}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run dist-sciml-lab end-to-end verification.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory to write verification_summary.json and dispatch_manifest.json",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    args = parser.parse_args()

    summary = run_all_verifications(output_dir=args.output_dir, seed=args.seed)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
