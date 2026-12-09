"""Pytest configuration ensuring XLA virtual devices are initialized before JAX import."""

from __future__ import annotations

from dist_sciml_lab import configure_runtime_env

configure_runtime_env(4)
