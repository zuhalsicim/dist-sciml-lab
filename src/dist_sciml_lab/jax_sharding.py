"""Multi-device JAX SPMD sharding over 4 virtual XLA CPU devices."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from dist_sciml_lab import configure_runtime_env

configure_runtime_env(4)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec  # noqa: E402


@dataclass(frozen=True)
class JAXShardingResult:
    num_devices: int
    mesh_shape: tuple[int, int]
    grid_shape: tuple[int, int]
    local_shard_shape: tuple[int, int]
    num_addressable_shards: int
    steps: int
    forward_max_abs_diff: float
    grad_max_abs_diff: float
    jax_sharded_max_diff: float
    final_energy: float

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["mesh_shape"] = list(self.mesh_shape)
        payload["grid_shape"] = list(self.grid_shape)
        payload["local_shard_shape"] = list(self.local_shard_shape)
        return payload


def _diffusion_reaction_rollout(
    u0: jax.Array,
    *,
    steps: int,
    dt: float,
    alpha: float,
    beta: float,
    h: float,
) -> jax.Array:
    inv_h2 = 1.0 / (h * h)

    def body(_: int, u: jax.Array) -> jax.Array:
        lap = (
            jnp.roll(u, 1, axis=0)
            + jnp.roll(u, -1, axis=0)
            + jnp.roll(u, 1, axis=1)
            + jnp.roll(u, -1, axis=1)
            - 4.0 * u
        ) * inv_h2
        return u + dt * (alpha * lap - beta * (u * u * u))

    return jax.lax.fori_loop(0, steps, body, u0)


def _initial_2d_field(grid_n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coords = np.linspace(0.0, 2.0 * np.pi, grid_n, endpoint=False, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords, indexing="ij")
    field = (
        0.7 * np.sin(xx) * np.cos(yy)
        + 0.4 * np.cos(2.0 * xx + 0.5) * np.sin(yy)
        + 0.1 * rng.standard_normal((grid_n, grid_n)).astype(np.float32)
    )
    return field.astype(np.float32)


def run_jax_sharding_verification(
    *,
    grid_n: int = 64,
    steps: int = 12,
    dt: float = 0.001,
    alpha: float = 0.15,
    beta: float = 0.25,
    seed: int = 42,
) -> JAXShardingResult:
    """Verify 2x2 Mesh NamedSharding equivalence against single-device execution."""
    devices = jax.devices()
    if len(devices) < 4:
        raise RuntimeError(
            f"Expected at least 4 XLA devices, found {len(devices)}. "
            "Ensure XLA_FLAGS='--xla_force_host_platform_device_count=4' is set before import."
        )

    mesh_devices = np.array(devices[:4]).reshape(2, 2)
    mesh = Mesh(mesh_devices, axis_names=("x", "y"))
    sharding = NamedSharding(mesh, PartitionSpec("x", "y"))
    if hasattr(jax.sharding, "make_single_device_sharding"):
        single_sharding = jax.sharding.make_single_device_sharding(devices[0])
    else:
        single_sharding = jax.sharding.SingleDeviceSharding(devices[0])

    h = float((2.0 * np.pi) / grid_n)
    u0_np = _initial_2d_field(grid_n=grid_n, seed=seed)

    def rollout_fn(u: jax.Array) -> jax.Array:
        return _diffusion_reaction_rollout(u, steps=steps, dt=dt, alpha=alpha, beta=beta, h=h)

    def energy_grad_fn(u: jax.Array) -> jax.Array:
        def energy(state: jax.Array) -> jax.Array:
            final_state = rollout_fn(state)
            return 0.5 * jnp.mean(final_state * final_state)

        return jax.grad(energy)(u)

    single_rollout = jax.jit(
        rollout_fn, in_shardings=single_sharding, out_shardings=single_sharding
    )
    single_grad = jax.jit(
        energy_grad_fn, in_shardings=single_sharding, out_shardings=single_sharding
    )

    sharded_rollout = jax.jit(rollout_fn, in_shardings=sharding, out_shardings=sharding)
    sharded_grad = jax.jit(energy_grad_fn, in_shardings=sharding, out_shardings=sharding)

    u0_single = jax.device_put(u0_np, single_sharding)
    u0_sharded = jax.device_put(u0_np, sharding)

    u_t_single = single_rollout(u0_single)
    u_t_sharded = sharded_rollout(u0_sharded)

    g_single = single_grad(u0_single)
    g_sharded = sharded_grad(u0_sharded)

    u_t_single_np = np.asarray(u_t_single)
    u_t_sharded_np = np.asarray(u_t_sharded)
    g_single_np = np.asarray(g_single)
    g_sharded_np = np.asarray(g_sharded)

    forward_max_abs_diff = float(np.max(np.abs(u_t_sharded_np - u_t_single_np)))
    grad_max_abs_diff = float(np.max(np.abs(g_sharded_np - g_single_np)))
    max_diff = max(forward_max_abs_diff, grad_max_abs_diff)
    final_energy = float(0.5 * np.mean(u_t_sharded_np * u_t_sharded_np))

    shards = u_t_sharded.addressable_shards
    local_shape = tuple(int(dim) for dim in shards[0].data.shape)

    return JAXShardingResult(
        num_devices=len(devices),
        mesh_shape=(2, 2),
        grid_shape=(grid_n, grid_n),
        local_shard_shape=(local_shape[0], local_shape[1]),
        num_addressable_shards=len(shards),
        steps=steps,
        forward_max_abs_diff=forward_max_abs_diff,
        grad_max_abs_diff=grad_max_abs_diff,
        jax_sharded_max_diff=max_diff,
        final_energy=final_energy,
    )
