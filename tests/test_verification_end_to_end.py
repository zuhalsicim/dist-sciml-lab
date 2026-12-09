"""End-to-end verification test spanning DDP, JAX, Dask, MLflow, and Go manifest schema."""

from __future__ import annotations

import json
from pathlib import Path

from dist_sciml_lab.run_verification import run_all_verifications


def test_end_to_end_verification_and_manifest_schema(tmp_path: Path) -> None:
    out_dir = tmp_path / "results"
    summary = run_all_verifications(
        output_dir=out_dir,
        tracking_dir=tmp_path / "mlflow_store",
        seed=42,
    )

    assert summary["all_gates_passed"] is True
    summary_file = out_dir / "verification_summary.json"
    manifest_file = out_dir / "dispatch_manifest.json"
    assert summary_file.is_file()
    assert manifest_file.is_file()

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "1.0"
    assert manifest["mlflow_run_id"]
    for metric_key in (
        "ddp_val_mse",
        "max_rank_param_diff",
        "jax_sharded_max_diff",
        "dask_max_diff",
    ):
        assert metric_key in manifest["verification_metrics"]

    job_ids = [job["id"] for job in manifest["jobs"]]
    assert len(job_ids) == 4
    assert len(set(job_ids)) == 4
