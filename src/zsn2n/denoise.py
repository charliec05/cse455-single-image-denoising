"""Fit a fresh ZS-N2N model to one noisy image without a clean target."""

from dataclasses import dataclass
import math
import random
import time
from typing import Iterable, NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import NoisePredictor, pair_downsample


@dataclass(frozen=True)
class DenoiseConfig:
    """Declared reproduction settings, not exact hyperparameters from the paper."""

    steps: int = 2000
    learning_rate: float = 0.001
    hidden_channels: int = 48
    negative_slope: float = 0.2
    lr_step: int = 1000
    lr_gamma: float = 0.5
    consistency_weight: float = 1.0
    seed: int = 0
    device: str = "cpu"
    deterministic: bool = True


@dataclass(frozen=True)
class Checkpoint:
    step: int
    output: np.ndarray
    loss: float
    residual_loss: float
    consistency_loss: float
    elapsed_seconds: float
    learning_rate: float


@dataclass(frozen=True)
class DenoiseResult:
    output: np.ndarray
    checkpoints: tuple[Checkpoint, ...]
    elapsed_seconds: float
    parameter_count: int
    device: str


class LossTerms(NamedTuple):
    total: torch.Tensor
    residual: torch.Tensor
    consistency: torch.Tensor


def _loss_terms(
    model: nn.Module,
    noisy: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    consistency_weight: float,
    denoised_full: torch.Tensor | None = None,
) -> LossTerms:
    denoised_first = first - model(first)
    denoised_second = second - model(second)
    residual = 0.5 * (
        F.mse_loss(denoised_first, second)
        + F.mse_loss(denoised_second, first)
    )
    if consistency_weight:
        if denoised_full is None:
            denoised_full = noisy - model(noisy)
        target_first, target_second = pair_downsample(denoised_full)
        consistency = 0.5 * (
            F.mse_loss(denoised_first, target_first)
            + F.mse_loss(denoised_second, target_second)
        )
    else:
        consistency = noisy.new_zeros(())
    return LossTerms(residual + consistency_weight * consistency, residual, consistency)


def loss_components(
    model: nn.Module, noisy: torch.Tensor, consistency_weight: float = 1.0
) -> LossTerms:
    """Compute equations (4) and (6), replacing each squared norm with its mean.

    Gradients pass through both sides of the consistency term. A zero weight
    removes that term entirely, including its full-resolution forward pass.
    """
    if not math.isfinite(consistency_weight) or consistency_weight < 0:
        raise ValueError("consistency_weight must be finite and nonnegative")
    first, second = pair_downsample(noisy)
    return _loss_terms(model, noisy, first, second, consistency_weight)


def _resolve_device(name: str) -> torch.device:
    if name not in {"cpu", "mps", "auto"}:
        raise ValueError("device must be 'cpu', 'mps', or 'auto'")
    available = torch.backends.mps.is_available()
    if name == "auto":
        name = "mps" if available else "cpu"
    if name == "mps" and not available:
        raise ValueError("MPS was requested but is unavailable")
    return torch.device(name)


def _synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def _validate_config(config: DenoiseConfig) -> None:
    for name in ("steps", "hidden_channels", "lr_step"):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("learning_rate", "lr_gamma"):
        value = getattr(config, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if not math.isfinite(config.consistency_weight) or config.consistency_weight < 0:
        raise ValueError("consistency_weight must be finite and nonnegative")
    if not math.isfinite(config.negative_slope) or not 0 <= config.negative_slope < 1:
        raise ValueError("negative_slope must be in [0, 1)")
    if isinstance(config.seed, bool) or not isinstance(config.seed, int) or not 0 <= config.seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")


def denoise(
    image: np.ndarray,
    config: DenoiseConfig | None = None,
    checkpoint_steps: Iterable[int] = (),
) -> DenoiseResult:
    """Denoise an HWC RGB floating-point array, without clipping input or output.

    Input is interpreted on the 0-to-1 image scale; noise may extend beyond it.
    Height and width must be even. A fresh model and optimizer are created per
    call. Checkpoints describe post-update outputs and post-update losses; zero
    optionally records initialization, and the final step is always recorded.
    A checkpoint's learning rate is the rate scheduled for the next update.

    Elapsed times include seeding, tensor/model/optimizer creation, optimization,
    and requested checkpoint extraction. They exclude caller-side image loading,
    noise generation, quality metrics, and saving. MPS work is synchronized.
    Deterministic algorithms are enforced on CPU when requested. MPS uses the
    supplied seed but is not claimed to be bitwise deterministic.
    Caller RNG states and the deterministic-algorithm setting are restored.
    """
    config = config or DenoiseConfig()
    _validate_config(config)
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a NumPy array with shape HWC and three channels")
    if not np.issubdtype(image.dtype, np.floating):
        raise ValueError("image must be floating-point, scaled to 0-to-1 image units")
    if not np.isfinite(image).all():
        raise ValueError("image contains non-finite values")
    if min(image.shape[:2]) < 2 or image.shape[0] % 2 or image.shape[1] % 2:
        raise ValueError("image height and width must be positive even numbers")
    requested = set(checkpoint_steps)
    if any(isinstance(step, bool) or not isinstance(step, int) or not 0 <= step <= config.steps for step in requested):
        raise ValueError("checkpoint steps must be integers between zero and config.steps")
    requested.add(config.steps)
    device = _resolve_device(config.device)
    _synchronize(device)
    started = time.perf_counter()
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    previous_python_rng = random.getstate()
    previous_numpy_rng = np.random.get_state()
    previous_torch_rng = torch.random.get_rng_state()
    previous_mps_rng = torch.mps.get_rng_state() if device.type == "mps" else None
    try:
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.random.default_generator.manual_seed(config.seed)
        if device.type == "mps":
            torch.mps.manual_seed(config.seed)
        if device.type == "cpu" and config.deterministic:
            torch.use_deterministic_algorithms(True)
        noisy = torch.from_numpy(np.array(image, dtype=np.float32, order="C", copy=True))
        noisy = noisy.permute(2, 0, 1).unsqueeze(0).to(device)
        first, second = pair_downsample(noisy)
        model = NoisePredictor(config.hidden_channels, config.negative_slope).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=config.lr_step, gamma=config.lr_gamma
        )
        checkpoints: list[Checkpoint] = []

        def record(step: int) -> None:
            with torch.no_grad():
                output = noisy - model(noisy)
                terms = _loss_terms(model, noisy, first, second, config.consistency_weight, output)
                output_array = output.squeeze(0).permute(1, 2, 0).cpu().numpy().copy()
                values = [float(value.item()) for value in terms]
            _synchronize(device)
            elapsed = time.perf_counter() - started
            if not np.isfinite(output_array).all() or not all(math.isfinite(value) for value in values):
                raise FloatingPointError(f"non-finite output or loss at step {step}")
            checkpoints.append(Checkpoint(
                step=step,
                output=output_array,
                loss=values[0],
                residual_loss=values[1],
                consistency_loss=values[2],
                elapsed_seconds=elapsed,
                learning_rate=float(optimizer.param_groups[0]["lr"]),
            ))

        if 0 in requested:
            record(0)
        model.train()
        for step in range(1, config.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            terms = _loss_terms(model, noisy, first, second, config.consistency_weight)
            terms.total.backward()
            optimizer.step()
            scheduler.step()
            if step in requested:
                record(step)
        _synchronize(device)
        elapsed = time.perf_counter() - started
        return DenoiseResult(
            output=checkpoints[-1].output,
            checkpoints=tuple(checkpoints),
            elapsed_seconds=elapsed,
            parameter_count=sum(parameter.numel() for parameter in model.parameters()),
            device=str(device),
        )
    finally:
        random.setstate(previous_python_rng)
        np.random.set_state(previous_numpy_rng)
        torch.random.set_rng_state(previous_torch_rng)
        if previous_mps_rng is not None:
            torch.mps.set_rng_state(previous_mps_rng)
        torch.use_deterministic_algorithms(previous_deterministic, warn_only=previous_warn_only)
