"""LIBERO-plus worker entrypoint with deterministic task/trial seeding.

The ordinary LIBERO evaluator is deliberately left untouched. This wrapper
installs Plus-only rollout hooks before dispatching to its existing worker
entrypoint, so Base, SAG-Coupling, and SAG-Residual share the same seeded environment
within a Plus task/trial while retaining their normal inference code paths.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig

from experiments.libero import eval_libero_single as _base
from experiments.libero.libero_plus_seeding import (
    EvaluationIdentity,
    apply_plus_seed,
    derive_episode_seed,
    derive_run_fingerprint,
)

_ORIGINAL_RUN_SINGLE_EPISODE = _base.run_single_episode
_ORIGINAL_RUN_SINGLE_TASK = _base.run_single_task


def _plus_episode_seed(cfg: Any, episode_idx: int) -> int:
    if not bool(cfg.EVALUATION.get("deterministic_task_trial_seeding", False)):
        raise ValueError(
            "LIBERO-plus evaluation requires "
            "EVALUATION.deterministic_task_trial_seeding=true."
        )
    if cfg.get("seed") is None:
        raise ValueError("LIBERO-plus deterministic task/trial seeding requires a top-level seed.")
    return derive_episode_seed(
        base_seed=int(cfg.seed),
        task_suite=str(cfg.EVALUATION.task_suite_name),
        task_id=int(cfg.EVALUATION.task_id),
        trial_idx=int(episode_idx),
    )


def _write_plus_heartbeat(cfg: Any, episode_idx: int) -> None:
    """Report Plus rollout liveness without changing the ordinary worker."""
    if os.environ.get("LIBERO_WORKER_MODE") != "1":
        return
    status_dir = os.environ.get("LIBERO_WORKER_STATUS_DIR")
    if status_dir is None:
        raise RuntimeError("LIBERO-plus worker heartbeat requires LIBERO_WORKER_STATUS_DIR.")
    worker_id = os.environ.get("LIBERO_WORKER_ID")
    if worker_id is None:
        worker_id = str(cfg.get("gpu_id", 0))
    _base.write_worker_status(
        Path(status_dir),
        worker_id,
        "running",
        f"{cfg.EVALUATION.task_suite_name},{int(cfg.EVALUATION.task_id)}: episode={int(episode_idx)}",
    )


def _heartbeat_interval_seconds() -> float:
    raw_interval = os.environ.get("LIBERO_PLUS_HEARTBEAT_INTERVAL_SECONDS", "30")
    try:
        interval = float(raw_interval)
    except ValueError as exc:
        raise ValueError(
            "LIBERO_PLUS_HEARTBEAT_INTERVAL_SECONDS must be a positive number."
        ) from exc
    if interval <= 0:
        raise ValueError("LIBERO_PLUS_HEARTBEAT_INTERVAL_SECONDS must be positive.")
    return interval


def _heartbeat_until_stopped(
    stop_event: threading.Event,
    cfg: Any,
    episode_idx: int,
    interval_seconds: float,
) -> None:
    while not stop_event.wait(interval_seconds):
        _write_plus_heartbeat(cfg, episode_idx)


def run_single_episode_with_plus_seed(*args, **kwargs):
    """Reset model and environment RNG streams immediately before env.reset()."""
    cfg = kwargs["cfg"]
    seed = _plus_episode_seed(cfg, int(kwargs["episode_idx"]))
    _write_plus_heartbeat(cfg, int(kwargs["episode_idx"]))
    apply_plus_seed(seed)
    env = kwargs["env"]
    seed_env = getattr(env, "seed", None)
    if not callable(seed_env):
        raise RuntimeError("LIBERO-plus environment does not provide env.seed(seed).")
    seed_env(seed)
    stop_event = threading.Event()
    heartbeat_thread = threading.Thread(
        target=_heartbeat_until_stopped,
        args=(stop_event, cfg, int(kwargs["episode_idx"]), _heartbeat_interval_seconds()),
        name="libero-plus-heartbeat",
        daemon=True,
    )
    heartbeat_thread.start()
    try:
        return _ORIGINAL_RUN_SINGLE_EPISODE(*args, **kwargs)
    finally:
        stop_event.set()
        heartbeat_thread.join()


def run_single_task_with_plus_seed_metadata(*args, **kwargs) -> dict:
    """Persist the protocol inputs needed to audit restart-safe evaluation."""
    result = _ORIGINAL_RUN_SINGLE_TASK(*args, **kwargs)
    cfg = kwargs["cfg"]
    identity = EvaluationIdentity(
        base_seed=int(cfg.seed),
        num_trials=int(cfg.EVALUATION.num_trials),
        run_fingerprint=derive_run_fingerprint(cfg),
    )
    result.update(
        identity.expected_task_result_metadata(
            str(cfg.EVALUATION.task_suite_name),
            int(cfg.EVALUATION.task_id),
        )
    )
    return result


_base.run_single_episode = run_single_episode_with_plus_seed
_base.run_single_task = run_single_task_with_plus_seed_metadata


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero_plus.yaml")
def main(cfg: DictConfig) -> None:
    _base.eval_single_process.__wrapped__(cfg)


if __name__ == "__main__":
    main()
