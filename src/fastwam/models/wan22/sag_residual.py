"""Deterministic speculative integration for SAG-Residual.

The module deliberately contains no model-specific code.  A caller supplies a
target velocity function that accepts a batch of action states and timesteps.
This keeps the acceptance/recovery rules independently testable and leaves the
base sampler untouched.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import torch


TargetVelocityFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def _validate_inputs(
    initial_state: torch.Tensor,
    timesteps: torch.Tensor,
    deltas: torch.Tensor,
    residual_threshold: float,
    initial_velocity: Optional[torch.Tensor],
    window_size: int,
) -> None:
    if initial_state.ndim < 1 or initial_state.shape[0] != 1:
        raise ValueError(
            "`initial_state` must have a leading batch dimension of one, "
            f"got shape {tuple(initial_state.shape)}"
        )
    if timesteps.ndim != 1 or deltas.ndim != 1:
        raise ValueError(
            f"`timesteps` and `deltas` must be 1D, got {tuple(timesteps.shape)} and {tuple(deltas.shape)}"
        )
    if timesteps.shape != deltas.shape:
        raise ValueError(
            f"`timesteps` and `deltas` must have the same length, got {timesteps.shape[0]} and {deltas.shape[0]}"
        )
    if timesteps.numel() == 0:
        raise ValueError("At least one inference step is required.")
    if not torch.isfinite(timesteps).all() or not torch.isfinite(deltas).all():
        raise ValueError("`timesteps` and `deltas` must contain only finite values.")
    threshold = float(residual_threshold)
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError(f"`residual_threshold` must be non-negative, got {residual_threshold}")
    if int(window_size) < 2:
        raise ValueError(f"`window_size` must be at least 2, got {window_size}")
    if initial_velocity is not None:
        if initial_velocity.shape != initial_state.shape:
            raise ValueError(
                "`initial_velocity` must have the same shape as `initial_state`, "
                f"got {tuple(initial_velocity.shape)} vs {tuple(initial_state.shape)}"
            )
        if not torch.isfinite(initial_velocity).all():
            raise ValueError("`initial_velocity` must contain only finite values.")


def _target_velocity(
    target_predictor: TargetVelocityFn,
    states: torch.Tensor,
    timesteps: torch.Tensor,
    stats: dict,
) -> torch.Tensor:
    output = target_predictor(states, timesteps)
    if not isinstance(output, torch.Tensor) or output.shape != states.shape:
        got_shape = None if not isinstance(output, torch.Tensor) else tuple(output.shape)
        raise ValueError(
            "`target_predictor` must return a tensor with the same shape as its state input, "
            f"got {got_shape} for input {tuple(states.shape)}"
        )
    if not torch.isfinite(output).all():
        raise ValueError("`target_predictor` returned non-finite velocities.")
    stats["target_calls"] += 1
    stats["target_steps"] += int(states.shape[0])
    stats["target_batch_sizes"].append(int(states.shape[0]))
    return output


def sag_residual_sample(
    *,
    initial_state: torch.Tensor,
    timesteps: torch.Tensor,
    deltas: torch.Tensor,
    target_predictor: TargetVelocityFn,
    residual_threshold: float,
    initial_velocity: Optional[torch.Tensor] = None,
    window_size: int = 2,
) -> tuple[torch.Tensor, dict]:
    """Integrate a deterministic action flow with SAG-Residual speculative windows.

    ``initial_state`` is the currently confirmed state ``x^(n)`` and must have
    shape ``[1, ...]``.  If ``initial_velocity`` is omitted, one target call is
    used to obtain the most recently available velocity before opening the first
    speculative window.  Each window evaluates the current state and all
    candidate predecessors together in one target batch.  Candidates are
    checked in temporal order; at the first rejection, the corresponding target
    Euler state is committed and later candidates in that window are discarded.
    """

    window_size = int(window_size)
    _validate_inputs(
        initial_state,
        timesteps,
        deltas,
        residual_threshold,
        initial_velocity,
        window_size,
    )
    threshold = float(residual_threshold)
    state = initial_state
    velocity = initial_velocity
    step_index = 0
    stats = {
        "window_count": 0,
        "accepted_steps": 0,
        "rejected_steps": 0,
        "target_calls": 0,
        "target_steps": 0,
        "target_batch_sizes": [],
        "residuals": [],
        "window_advancements": [],
        "accepted_prefix_lengths": [],
    }

    if velocity is None:
        velocity = _target_velocity(
            target_predictor,
            state,
            timesteps[:1].to(device=state.device, dtype=state.dtype),
            stats,
        )

    while step_index < timesteps.numel():
        remaining = timesteps.numel() - step_index
        stats["window_count"] += 1

        if remaining == 1:
            candidate = state + deltas[step_index].to(state) * velocity
            target_velocity = _target_velocity(
                target_predictor,
                state,
                timesteps[step_index : step_index + 1].to(
                    device=state.device,
                    dtype=state.dtype,
                ),
                stats,
            )
            target_state = state + deltas[step_index].to(state) * target_velocity
            residual = torch.linalg.vector_norm((candidate - target_state).reshape(-1))
            residual_value = float(residual.detach().item())
            stats["residuals"].append([residual_value])
            if residual_value <= threshold:
                state = candidate
                stats["accepted_steps"] += 1
                stats["accepted_prefix_lengths"].append(1)
            else:
                state = target_state
                stats["rejected_steps"] += 1
                stats["accepted_prefix_lengths"].append(0)
            velocity = target_velocity
            stats["window_advancements"].append(1)
            step_index += 1
            continue

        window_steps = min(window_size, remaining)
        # Cheap frozen-velocity proposal for the future states in this window.
        candidates: list[torch.Tensor] = []
        predecessor = state
        for offset in range(window_steps):
            candidate = predecessor + deltas[step_index + offset].to(state) * velocity
            candidates.append(candidate)
            predecessor = candidate

        # To build the target Euler reference for candidate j, evaluate the
        # target velocity at its predecessor. The first predecessor is the
        # confirmed state; later predecessors are speculative candidates.
        target_predecessors = [state, *candidates[:-1]]
        target_states = torch.cat(target_predecessors, dim=0)
        target_times = timesteps[step_index : step_index + window_steps].to(
            device=state.device,
            dtype=state.dtype,
        )
        target_velocities = _target_velocity(target_predictor, target_states, target_times, stats)

        target_states_after_step: list[torch.Tensor] = []
        for offset in range(window_steps):
            target_states_after_step.append(
                target_predecessors[offset]
                + deltas[step_index + offset].to(state) * target_velocities[offset : offset + 1]
            )
        residuals = [
            float(
                torch.linalg.vector_norm(
                    (candidates[offset] - target_states_after_step[offset]).reshape(-1)
                )
                .detach()
                .item()
            )
            for offset in range(window_steps)
        ]
        stats["residuals"].append(residuals)

        advancement = window_steps
        accepted_prefix_length = 0
        for offset, residual in enumerate(residuals):
            if residual <= threshold:
                stats["accepted_steps"] += 1
                accepted_prefix_length += 1
                continue

            # The first rejected candidate is recovered from its target Euler
            # state. Later candidates have an invalid predecessor and are
            # discarded, so the window advances through this rejected step.
            state = target_states_after_step[offset]
            velocity = target_velocities[offset : offset + 1]
            stats["rejected_steps"] += 1
            advancement = offset + 1
            break
        else:
            state = candidates[-1]
            velocity = target_velocities[-1:]

        stats["window_advancements"].append(advancement)
        stats["accepted_prefix_lengths"].append(accepted_prefix_length)
        step_index += advancement

    return state, stats
