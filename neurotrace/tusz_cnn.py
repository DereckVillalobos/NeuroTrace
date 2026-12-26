"""Compact CPU CNN, deterministic fitting and numeric-only checkpoint IO."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .tusz_experiment import BenchmarkError

INPUT_SHAPE = (2, 512)
ARCHITECTURE = "eeg-conv1d-v1"


@dataclass(frozen=True)
class CNNConfig:
    epochs: int = 25
    patience: int = 4
    batch_size: int = 32
    threads: int = 2
    max_window_mib: int = 512

    def __post_init__(self) -> None:
        bounds = (
            (self.epochs, 1, 200),
            (self.patience, 1, 50),
            (self.batch_size, 1, 512),
            (self.threads, 1, 16),
            (self.max_window_mib, 1, 4096),
        )
        if any(
            type(value) is not int or not low <= value <= high
            for value, low, high in bounds
        ):
            raise BenchmarkError("invalid_cnn_config")


class CompactEEGCNN(nn.Module):
    """Accept microvolts in [batch, 2, 512] and return one logit per window."""

    center_uv: torch.Tensor
    scale_uv: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("center_uv", torch.zeros(1, 2, 1))
        self.register_buffer("scale_uv", torch.ones(1, 2, 1))
        self.layers = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=15, stride=2, padding=7, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=9, stride=2, padding=4, bias=False),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 32, kernel_size=7, padding=3, bias=False),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(128, 1),
        )

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        if eeg.ndim != 3 or tuple(eeg.shape[1:]) != INPUT_SHAPE:
            raise ValueError("Expected EEG shaped [batch, 2, 512]")
        return self.layers((eeg - self.center_uv) / self.scale_uv).squeeze(1)


@contextmanager
def cpu_reproducible(threads: int) -> Iterator[None]:
    """Restore process settings and CPU RNG after an offline experiment."""
    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    old_dtype = torch.get_default_dtype()
    with torch.random.fork_rng(devices=[]):
        try:
            torch.set_num_threads(threads)
            torch.use_deterministic_algorithms(True)
            torch.set_default_dtype(torch.float32)
            yield
        finally:
            torch.set_default_dtype(old_dtype)
            torch.use_deterministic_algorithms(old_deterministic, warn_only=old_warn)
            torch.set_num_threads(old_threads)


def _fit_normalization(
    eeg: torch.Tensor, indices: np.ndarray, batch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    sums = torch.zeros(2, dtype=torch.float64)
    squared = torch.zeros_like(sums)
    for start in range(0, len(indices), batch_size):
        batch = eeg[indices[start : start + batch_size]].to(torch.float64)
        sums += batch.sum(dim=(0, 2))
        squared += batch.square().sum(dim=(0, 2))
    n = len(indices) * INPUT_SHAPE[1]
    center = sums / n
    scale = (squared / n - center.square()).clamp_min(0).sqrt()
    scale = torch.where(scale < 1e-6, 1.0, scale)
    return center.float(), scale.float()


def predict(
    model: CompactEEGCNN,
    eeg: torch.Tensor,
    batch_size: int,
    indices: np.ndarray | None = None,
) -> np.ndarray:
    """Run batched CPU inference including the stored training normalization."""
    model.eval()
    with torch.inference_mode():
        if indices is None:
            batches = iter(eeg.split(batch_size))
        else:
            batches = (
                eeg[indices[start : start + batch_size]]
                for start in range(0, len(indices), batch_size)
            )
        return np.concatenate(
            [torch.sigmoid(model(batch)).numpy() for batch in batches]
        )


def _validation_loss(
    model: CompactEEGCNN,
    eeg: torch.Tensor,
    labels: torch.Tensor,
    indices: np.ndarray,
    batch_size: int,
) -> float:
    model.eval()
    total = 0.0
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            batch = indices[start : start + batch_size]
            total += F.binary_cross_entropy_with_logits(
                model(eeg[batch]), labels[batch], reduction="sum"
            ).item()
    return total / len(indices)


@dataclass(frozen=True)
class FitResult:
    model: CompactEEGCNN
    selected_epoch: int
    learning_curve: list[dict[str, float | int]]
    positive_weight: float
    seconds: float


def fit_cnn(
    eeg: torch.Tensor,
    labels: torch.Tensor,
    groups: np.ndarray,
    fit: np.ndarray,
    *,
    config: CNNConfig,
    learning_rate: float,
    seed: int,
    epochs: int,
    validation: np.ndarray | None = None,
) -> FitResult:
    """Fit only on fit indices. A separate patient group can select the epoch."""
    if validation is not None and (
        not len(validation) or set(groups[fit]).intersection(groups[validation])
    ):
        raise ValueError("CNN fit and stopping patients must be disjoint")
    positives = int((labels[fit] == 1).sum().item())
    negatives = int((labels[fit] == 0).sum().item())
    if not positives or not negatives or positives + negatives != len(fit):
        raise BenchmarkError("insufficient_cnn_fit_classes")
    began = perf_counter_ns()
    torch.random.default_generator.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = CompactEEGCNN()
    center, scale = _fit_normalization(eeg, fit, config.batch_size)
    model.center_uv.copy_(center.reshape(1, 2, 1))
    model.scale_uv.copy_(scale.reshape(1, 2, 1))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negatives / positives))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=0.001
    )
    best_loss = float("inf")
    selected_epoch = epochs
    curve = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        # Shuffle optimizer batches after grouping patients, never to form a split.
        shuffled = fit[torch.randperm(len(fit), generator=generator).numpy()]
        for start in range(0, len(fit), config.batch_size):
            batch = shuffled[start : start + config.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(eeg[batch]), labels[batch])
            if not torch.isfinite(loss):
                raise BenchmarkError("nonfinite_cnn_loss")
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        point: dict[str, float | int] = {
            "epoch": epoch,
            "fit_weighted_bce": total / len(fit),
        }
        curve.append(point)
        if validation is not None:
            val_loss = _validation_loss(
                model, eeg, labels, validation, config.batch_size
            )
            if not np.isfinite(val_loss):
                raise BenchmarkError("nonfinite_cnn_loss")
            point["stopping_bce"] = val_loss
            if val_loss < best_loss - 1e-5:
                selected_epoch, best_loss = epoch, val_loss
            elif epoch - selected_epoch >= config.patience:
                break
    # Selection-only models are discarded. The caller refits from scratch for
    # selected_epoch on the complete outer fit set before making OOF predictions.
    return FitResult(
        model.eval(),
        selected_epoch,
        curve,
        negatives / positives,
        (perf_counter_ns() - began) / 1e9,
    )


def checkpoint_bytes(model: nn.Module) -> bytes:
    """Fixed-order little-endian float32 parameters and normalization buffers."""
    return b"".join(
        value.detach().cpu().numpy().astype("<f4", copy=False).tobytes()
        for value in model.state_dict().values()
    )


def load_checkpoint(payload: bytes) -> CompactEEGCNN:
    """Restore the fixed architecture, validating shape, finite values and scale."""
    with torch.random.fork_rng(devices=[]):
        model = CompactEEGCNN().float()
    state = model.state_dict()
    if len(payload) != 4 * sum(value.numel() for value in state.values()):
        raise ValueError("Wrong CNN weight size")
    values = np.frombuffer(payload, dtype="<f4")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite CNN checkpoint")
    offset = 0
    with torch.no_grad():
        for value in state.values():
            stop = offset + value.numel()
            value.copy_(
                torch.from_numpy(values[offset:stop].astype(np.float32)).reshape(
                    value.shape
                )
            )
            offset = stop
    if not torch.all(model.scale_uv > 0):
        raise ValueError("Invalid CNN normalization scale")
    return model.eval()


def model_statistics(model: CompactEEGCNN) -> dict[str, Any]:
    """Measure the CPU path with a synthetic zero window, including sigmoid."""
    sample = torch.zeros(1, *INPUT_SHAPE)
    timings = []
    model.eval()
    with torch.inference_mode():
        for iteration in range(60):
            began = perf_counter_ns()
            torch.sigmoid(model(sample))
            elapsed = (perf_counter_ns() - began) / 1e6
            if iteration >= 10:
                timings.append(elapsed)
    return {
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "weights_bytes": len(checkpoint_bytes(model)),
        "latency_ms_batch1": {
            "median": float(np.median(timings)),
            "p95": float(np.percentile(timings, 95)),
            "warmup": 10,
            "repetitions": 50,
        },
    }
