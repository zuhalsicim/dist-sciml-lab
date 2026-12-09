"""Distributed scientific ML training, parallel sweeps, and verification utilities."""

from __future__ import annotations

import os


def configure_runtime_env(num_jax_devices: int = 4) -> None:
    """Configure virtual XLA CPU devices and quiet MLflow hints before backend init."""
    flag = f"--xla_force_host_platform_device_count={num_jax_devices}"
    existing = os.environ.get("XLA_FLAGS", "").strip()
    if "--xla_force_host_platform_device_count=" not in existing:
        os.environ["XLA_FLAGS"] = f"{existing} {flag}".strip() if existing else flag
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


configure_runtime_env()

__all__ = ["configure_runtime_env"]
