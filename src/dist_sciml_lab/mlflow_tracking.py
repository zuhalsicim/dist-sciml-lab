"""Local file-backed MLflow tracking and programmatic MlflowClient verification."""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from dist_sciml_lab import configure_runtime_env

configure_runtime_env()

import mlflow  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402


@dataclass(frozen=True)
class MLflowVerificationResult:
    tracking_uri: str
    experiment_name: str
    run_id: str
    params_verified: int
    metrics_verified: int
    artifacts_verified: list[str]
    roundtrip_ok: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def build_sqlite_tracking_uri(tracking_dir: Path) -> str:
    """Return a cross-platform SQLAlchemy SQLite URI inside a local directory."""
    db_path = (tracking_dir.resolve() / "mlflow.db").as_posix()
    return f"sqlite:///{db_path}"


def dispose_client_engine(client: MlflowClient) -> None:
    """Dispose SQLAlchemy connection pools so temporary SQLite stores close cleanly on Windows."""
    store = getattr(client._tracking_client, "store", None)
    engine = getattr(store, "engine", None)
    if engine is not None:
        engine.dispose()


def log_and_verify_experiment(
    *,
    tracking_dir: Path,
    experiment_name: str,
    params: dict[str, str | int | float],
    metrics: dict[str, float],
    artifact_payloads: dict[str, dict[str, object]],
) -> MLflowVerificationResult:
    """Log parameters, metrics, and JSON artifacts to MLflow and verify round-trip integrity."""
    tracking_root = tracking_dir.resolve()
    tracking_root.mkdir(parents=True, exist_ok=True)
    artifact_root = (tracking_root / "artifacts").resolve()
    artifact_root.mkdir(parents=True, exist_ok=True)

    tracking_uri = build_sqlite_tracking_uri(tracking_root)
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    try:
        existing = client.get_experiment_by_name(experiment_name)
        if existing is None:
            experiment_id = client.create_experiment(
                experiment_name,
                artifact_location=artifact_root.as_uri(),
            )
        else:
            experiment_id = existing.experiment_id

        with mlflow.start_run(experiment_id=experiment_id) as run:
            run_id = run.info.run_id
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})

            with tempfile.TemporaryDirectory() as staging_dir:
                staging = Path(staging_dir)
                for filename, payload in artifact_payloads.items():
                    file_path = staging / filename
                    file_path.write_text(
                        json.dumps(payload, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8",
                        newline="\n",
                    )
                    mlflow.log_artifact(str(file_path))

        fetched = client.get_run(run_id)
        for key, value in params.items():
            actual = fetched.data.params.get(key)
            if actual != str(value):
                raise AssertionError(
                    f"MLflow param mismatch for {key}: {actual!r} != {str(value)!r}"
                )

        for key, value in metrics.items():
            actual_val = fetched.data.metrics.get(key)
            if actual_val is None or not math.isclose(
                actual_val, float(value), rel_tol=0.0, abs_tol=1e-12
            ):
                raise AssertionError(
                    f"MLflow metric mismatch for {key}: {actual_val!r} != {float(value)!r}"
                )

        listed = {art.path for art in client.list_artifacts(run_id)}
        verified_artifacts: list[str] = []
        with tempfile.TemporaryDirectory() as dl_dir:
            for filename, expected_payload in sorted(artifact_payloads.items()):
                if filename not in listed:
                    raise AssertionError(f"Missing MLflow artifact {filename!r} in {listed}")
                downloaded = Path(
                    client.download_artifacts(run_id, filename, dst_path=dl_dir)
                )
                loaded = json.loads(downloaded.read_text(encoding="utf-8"))
                if loaded != expected_payload:
                    raise AssertionError(f"Round-trip artifact content mismatch for {filename}")
                verified_artifacts.append(filename)

        return MLflowVerificationResult(
            tracking_uri=tracking_uri,
            experiment_name=experiment_name,
            run_id=run_id,
            params_verified=len(params),
            metrics_verified=len(metrics),
            artifacts_verified=verified_artifacts,
            roundtrip_ok=True,
        )
    finally:
        dispose_client_engine(client)
