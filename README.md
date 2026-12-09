# dist-sciml-lab

Reproducible distributed scientific machine learning verification across PyTorch DistributedDataParallel (DDP), JAX multi-device SPMD sharding, Dask parallel sweeps, local MLflow tracking, a concurrent Go worker dispatcher, and Terraform AWS Batch infrastructure.

Every component runs deterministically on CPU in GitHub Actions CI without mocks.

## What this repository verifies

1. **Multi-rank PyTorch DDP parity and a real failure mode (`src/dist_sciml_lab/ddp_training.py`)**
   - Trains a residual 1D periodic convolutional surrogate on trajectories from a conservative 4th-order Runge-Kutta solver for the 1D periodic viscous Burgers equation (`u_t + (0.5 u^2)_x = nu u_xx`, `Nx = 64`, `nu = 0.05`, `T = 0.2`).
   - Spawns 2 local processes with `torch.multiprocessing.spawn` over the `gloo` backend and verifies exact weight parity across ranks (`max_rank_param_diff == 0.0`) and convergence equivalence against a single-process reference run.
   - Reproduces a common multi-rank configuration bug: keeping the single-process batch size per rank without learning-rate adjustment, dividing loss by `world_size` on top of DDP gradient averaging, and omitting `DistributedSampler.set_epoch(epoch)`. That configuration runs without errors while degrading validation MSE by `4.86x`.

2. **JAX 4-device SPMD sharding (`src/dist_sciml_lab/jax_sharding.py`)**
   - Initializes 4 virtual XLA CPU devices (`XLA_FLAGS="--xla_force_host_platform_device_count=4"`) arranged as a `2x2` `jax.sharding.Mesh` with `NamedSharding(mesh, PartitionSpec("x", "y"))`.
   - Runs a 12-step 2D periodic diffusion-reaction stencil (`64x64` grid partitioned into four `32x32` shards with cross-device halo shifts) and its reverse-mode energy gradient (`jax.grad`), comparing both against single-device execution.

3. **Out-of-core Dask Array and Dask Bag parameter sweep (`src/dist_sciml_lab/dask_sweep.py`)**
   - Evaluates Burgers trajectories across 6 viscosities (`0.02` through `0.12`), 8 initial conditions, and 51 time snapshots using chunked `dask.array` energy and FFT spectral diagnostics plus `dask.bag` summary reductions.
   - Verifies numerical agreement with eager NumPy (`< 1e-12`) and checks that energy dissipation increases monotonically with viscosity.

4. **Local MLflow tracking and programmatic verification (`src/dist_sciml_lab/mlflow_tracking.py`)**
   - Logs all parameters, verification metrics, and a JSON snapshot artifact into a local SQLite-backed MLflow store (`mlflow.set_tracking_uri`), then reads them back through `MlflowClient` to check exact metric and artifact round-trip integrity.

5. **Go concurrent dispatcher (`go-dispatcher/`)**
   - Pure Go standard-library worker pool (`cmd/dispatcher`, `internal/queue`) using goroutines, channels, `context.WithTimeout`, deterministic exponential retry backoff, and JSON manifest schema verification against `results/dispatch_manifest.json`.
   - Tested in CI with `gofmt`, `go vet ./...`, and `go test -race -v ./...`.

6. **Terraform infrastructure template (`infra/main.tf`)**
   - Defines an encrypted, versioned, private S3 artifact bucket alongside an AWS Batch Fargate compute environment, job queue, and job definition for running scientific sweeps.
   - Validated in CI with `terraform fmt -check -recursive infra`, `terraform init -backend=false`, and `terraform validate`.

## Verified measurements (`results/verification_summary.json`)

| Check | Metric | Verified value | Gate |
| :--- | :--- | :--- | :--- |
| PyTorch DDP (2 ranks, `gloo`) | `initial_val_mse` | `1.741670e-02` | baseline |
| PyTorch DDP (2 ranks, `gloo`) | `single_val_mse` | `4.282934e-06` | reference |
| PyTorch DDP (2 ranks, `gloo`) | `ddp_val_mse` | `4.282933e-06` | `< 0.1 * initial_val_mse` |
| PyTorch DDP (2 ranks, `gloo`) | `ddp_single_val_mse_diff` | `9.094947e-13` | `< 1e-4` |
| PyTorch DDP (2 ranks, `gloo`) | `max_rank_param_diff` | `0.0` | `== 0.0` |
| PyTorch DDP failure mode | `misconfigured_ddp_val_mse` | `2.080587e-05` | `> 1.5 * ddp_val_mse` (`4.86x` worse) |
| JAX 2x2 SPMD (`4` CPU devices) | `forward_max_abs_diff` | `0.0` | `< 1e-6` |
| JAX 2x2 SPMD (`4` CPU devices) | `grad_max_abs_diff` | `0.0` | `< 1e-6` |
| JAX 2x2 SPMD (`4` CPU devices) | `jax_sharded_max_diff` | `0.0` | `< 1e-6` |
| Dask Array energy vs NumPy | `dask_array_energy_max_diff` | `1.387779e-17` | `< 1e-12` |
| Dask Array FFT spectrum vs NumPy | `dask_array_spectrum_max_diff` | `6.938894e-18` | `< 1e-12` |
| Dask Bag sweep vs NumPy | `dask_bag_summary_max_diff` | `0.0` | `< 1e-12` |
| MLflow `MlflowClient` round-trip | `params / metrics / artifacts` | `8 / 14 / 1` | `roundtrip_ok == true` |

Energy dissipation fraction across the 6-viscosity Burgers sweep increases strictly with viscosity:
`0.02374` (`nu=0.02`), `0.04582` (`nu=0.04`), `0.06655` (`nu=0.06`), `0.08604` (`nu=0.08`), `0.10443` (`nu=0.10`), and `0.12181` (`nu=0.12`).

## Running locally

### Python verification and tests

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv pip install -e ".[dev]"

ruff check src tests
pytest -v
python -m dist_sciml_lab.run_verification
```

### Go dispatcher

```bash
cd go-dispatcher
go vet ./...
go test -race -v ./...
go run ./cmd/dispatcher -manifest ../results/dispatch_manifest.json
```

### Terraform validation

```bash
terraform fmt -check -recursive infra
terraform -chdir=infra init -backend=false
terraform -chdir=infra validate
```

## Repository layout

- `src/dist_sciml_lab/pde_data.py`: 1D periodic viscous Burgers RK4 solver and dataset builder.
- `src/dist_sciml_lab/ddp_training.py`: Single-process reference, synchronized 2-rank DDP, and misconfigured DDP failure mode.
- `src/dist_sciml_lab/jax_sharding.py`: 4-device `2x2` `Mesh` and `NamedSharding` 2D stencil plus adjoint gradient check.
- `src/dist_sciml_lab/dask_sweep.py`: Chunked Dask Array and Dask Bag spectral sweep verified against eager NumPy.
- `src/dist_sciml_lab/mlflow_tracking.py`: Local SQLite-backed MLflow logging and `MlflowClient` verification.
- `src/dist_sciml_lab/run_verification.py`: End-to-end runner producing `results/verification_summary.json` and `results/dispatch_manifest.json`.
- `go-dispatcher/`: Concurrent Go worker pool and manifest validator.
- `infra/main.tf`: AWS S3 artifact bucket and AWS Batch Fargate compute definition.
- `tests/`: Pytest suite covering PDE invariants, DDP parity, JAX sharding, Dask parity, MLflow round-trips, and manifest schema.

## License

Apache-2.0. See `LICENSE` and `CITATION.cff`.
