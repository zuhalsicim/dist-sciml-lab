"""Multi-rank PyTorch DDP (gloo) neural PDE surrogate training and parity checks."""

from __future__ import annotations

import copy
import os
import socket
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler

from dist_sciml_lab.pde_data import build_burgers_dataset


class PeriodicBurgersNet(nn.Module):
    """Residual 1D circular-padded CNN surrogate for periodic Burgers evolution."""

    def __init__(self, hidden_channels: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, hidden_channels, kernel_size=5, padding=2, padding_mode="circular"),
            nn.GELU(),
            nn.Conv1d(
                hidden_channels,
                hidden_channels,
                kernel_size=5,
                padding=2,
                padding_mode="circular",
            ),
            nn.GELU(),
            nn.Conv1d(hidden_channels, 1, kernel_size=5, padding=2, padding_mode="circular"),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


@dataclass(frozen=True)
class DDPExperimentResult:
    world_size: int
    epochs: int
    global_batch_size: int
    learning_rate: float
    single_val_mse: float
    ddp_val_mse: float
    ddp_single_val_mse_diff: float
    max_rank_param_diff: float
    misconfigured_ddp_val_mse: float
    misconfigured_degradation_ratio: float
    initial_val_mse: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _evaluate_mse(model: nn.Module, x_val: torch.Tensor, y_val: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        pred = model(x_val)
        return float(torch.mean((pred - y_val) ** 2).item())


def _train_single_process(
    init_state: dict[str, torch.Tensor],
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> tuple[float, dict[str, torch.Tensor]]:
    torch.manual_seed(seed)
    model = PeriodicBurgersNet()
    model.load_state_dict(copy.deepcopy(init_state))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    n_samples = x_train.shape[0]
    n_batches = n_samples // batch_size

    model.train()
    for epoch in range(epochs):
        gen = torch.Generator()
        gen.manual_seed(seed + epoch)
        perm = torch.randperm(n_samples, generator=gen)
        for batch_idx in range(n_batches):
            idx = perm[batch_idx * batch_size : (batch_idx + 1) * batch_size]
            optimizer.zero_grad(set_to_none=True)
            pred = model(x_train[idx])
            loss = criterion(pred, y_train[idx])
            loss.backward()
            optimizer.step()

    val_mse = _evaluate_mse(model, x_val, y_val)
    final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return val_mse, final_state


def _ddp_worker(
    rank: int,
    world_size: int,
    port: int,
    payload_path: str,
    out_dir: str,
    epochs: int,
    global_batch_size: int,
    lr: float,
    seed: int,
    misconfigured: bool,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if os.name == "nt":
        os.environ.setdefault("USE_LIBUV", "0")

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(seed + rank)
        payload = torch.load(payload_path, map_location="cpu", weights_only=False)
        x_train: torch.Tensor = payload["x_train"]
        y_train: torch.Tensor = payload["y_train"]
        x_val: torch.Tensor = payload["x_val"]
        y_val: torch.Tensor = payload["y_val"]
        init_state: dict[str, torch.Tensor] = payload["init_state"]

        model = PeriodicBurgersNet()
        model.load_state_dict(copy.deepcopy(init_state))
        ddp_model = DDP(model)

        dataset = TensorDataset(x_train, y_train)
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=seed,
            drop_last=True,
        )

        # Misconfigured failure mode: keeps single-process batch size per rank
        # (doubling global batch without LR scaling), forgets sampler.set_epoch,
        # and divides loss by world_size on top of DDP's built-in gradient mean.
        local_batch = global_batch_size if misconfigured else (global_batch_size // world_size)
        loader = DataLoader(dataset, batch_size=local_batch, sampler=sampler, drop_last=True)

        optimizer = torch.optim.Adam(ddp_model.parameters(), lr=lr)
        criterion = nn.MSELoss()

        ddp_model.train()
        for epoch in range(epochs):
            if not misconfigured:
                sampler.set_epoch(epoch)
            for bx, by in loader:
                optimizer.zero_grad(set_to_none=True)
                pred = ddp_model(bx)
                loss = criterion(pred, by)
                if misconfigured:
                    loss = loss / float(world_size)
                loss.backward()
                optimizer.step()

        val_mse = _evaluate_mse(ddp_model.module, x_val, y_val)
        state = {k: v.detach().cpu().clone() for k, v in ddp_model.module.state_dict().items()}
        torch.save(
            {"rank": rank, "val_mse": val_mse, "state_dict": state},
            Path(out_dir) / f"rank_{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def _run_ddp_job(
    payload: dict[str, object],
    *,
    world_size: int,
    epochs: int,
    global_batch_size: int,
    lr: float,
    seed: int,
    misconfigured: bool,
) -> tuple[float, float]:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        payload_path = tmp / "payload.pt"
        torch.save(payload, payload_path)
        port = _find_free_port()

        mp.spawn(
            _ddp_worker,
            args=(
                world_size,
                port,
                str(payload_path),
                str(tmp),
                epochs,
                global_batch_size,
                lr,
                seed,
                misconfigured,
            ),
            nprocs=world_size,
            join=True,
        )

        rank_outputs = [
            torch.load(tmp / f"rank_{r}.pt", map_location="cpu", weights_only=False)
            for r in range(world_size)
        ]

    state_0 = rank_outputs[0]["state_dict"]
    max_diff = 0.0
    for r in range(1, world_size):
        state_r = rank_outputs[r]["state_dict"]
        for name, tensor_0 in state_0.items():
            diff = float(torch.max(torch.abs(tensor_0 - state_r[name])).item())
            if diff > max_diff:
                max_diff = diff

    return float(rank_outputs[0]["val_mse"]), max_diff


def run_ddp_verification(
    *,
    world_size: int = 2,
    epochs: int = 24,
    global_batch_size: int = 32,
    lr: float = 3e-3,
    n_train: int = 256,
    n_val: int = 64,
    seed: int = 42,
) -> DDPExperimentResult:
    """Compare single-process, synchronized 2-rank DDP, and misconfigured DDP training."""
    if global_batch_size % world_size != 0:
        raise ValueError("global_batch_size must be divisible by world_size")

    data = build_burgers_dataset(n_train=n_train, n_val=n_val, seed=seed)
    x_train = torch.from_numpy(data["x_train"]).unsqueeze(1)
    y_train = torch.from_numpy(data["y_train"]).unsqueeze(1)
    x_val = torch.from_numpy(data["x_val"]).unsqueeze(1)
    y_val = torch.from_numpy(data["y_val"]).unsqueeze(1)

    torch.manual_seed(seed)
    init_model = PeriodicBurgersNet()
    initial_val_mse = _evaluate_mse(init_model, x_val, y_val)
    init_state = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}

    single_val_mse, _ = _train_single_process(
        init_state,
        x_train,
        y_train,
        x_val,
        y_val,
        epochs=epochs,
        batch_size=global_batch_size,
        lr=lr,
        seed=seed,
    )

    payload: dict[str, object] = {
        "x_train": x_train,
        "y_train": y_train,
        "x_val": x_val,
        "y_val": y_val,
        "init_state": init_state,
    }

    ddp_val_mse, max_rank_param_diff = _run_ddp_job(
        payload,
        world_size=world_size,
        epochs=epochs,
        global_batch_size=global_batch_size,
        lr=lr,
        seed=seed,
        misconfigured=False,
    )

    misconfigured_val_mse, _ = _run_ddp_job(
        payload,
        world_size=world_size,
        epochs=epochs,
        global_batch_size=global_batch_size,
        lr=lr,
        seed=seed,
        misconfigured=True,
    )

    ratio = misconfigured_val_mse / max(ddp_val_mse, 1e-12)
    return DDPExperimentResult(
        world_size=world_size,
        epochs=epochs,
        global_batch_size=global_batch_size,
        learning_rate=lr,
        single_val_mse=single_val_mse,
        ddp_val_mse=ddp_val_mse,
        ddp_single_val_mse_diff=abs(ddp_val_mse - single_val_mse),
        max_rank_param_diff=max_rank_param_diff,
        misconfigured_ddp_val_mse=misconfigured_val_mse,
        misconfigured_degradation_ratio=ratio,
        initial_val_mse=initial_val_mse,
    )


def summarize_numpy_parity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)))
