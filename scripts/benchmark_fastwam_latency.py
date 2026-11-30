"""Benchmark FastWAM VAE, Visual, Action, and Overall latency from saved inputs."""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from statistics import fmean, median, stdev
from typing import Any, Callable

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastwam.prompts import DEFAULT_PROMPT
from fastwam.utils.cuda_latency_benchmark import (
    CudaBenchmarkResult,
    run_cuda_benchmark,
    run_cuda_paired_benchmark,
)
from fastwam.utils.latency_samples import LatencySampleArtifact, load_latency_samples
from fastwam.utils.pytorch_utils import set_global_seed
from fastwam.utils.sag_coupling_randomness import derive_sag_coupling_replan_seeds
from fastwam.utils.sag_coupling_timing import SAGCouplingExecutionTiming


_SAG_COUPLING_MODES = frozenset(
    ("sag_coupling", "sag_coupling_serial")
)


def _benchmark_config(cfg: DictConfig) -> DictConfig:
    evaluation = cfg.get("EVALUATION", {})
    overrides = cfg.get("LATENCY_BENCHMARK", {})
    result = OmegaConf.merge(
        {
            "sample_path": None,
            "output_path": "./latency_benchmark/fastwam_latency.json",
            "warmup": 5,
            "iterations": 10,
            "model_seed": 42,
            "action_horizon": None,
            "num_inference_steps": None,
            "action_infer_mode": "base",
            "sag_residual_threshold": evaluation.get("sag_residual_threshold", 0.05),
            "sag_residual_window_size": evaluation.get("sag_residual_window_size", 4),
            "sag_coupling_lambda": evaluation.get("sag_coupling_lambda", 0.1),
            "sag_coupling_lambda_last_step": evaluation.get("sag_coupling_lambda_last_step"),
            "sag_coupling_window_size": evaluation.get("sag_coupling_window_size", 4),
            "sag_coupling_draft_mode": evaluation.get("sag_coupling_draft_mode", "frozen_clean_action"),
            "sag_coupling_reuse_rejected_clean_action": evaluation.get("sag_coupling_reuse_rejected_clean_action", True),
            "sag_coupling_execution_timing": False,
            # When supplied, each index is mapped to an episode index in the
            # SAG-Coupling replan-stream derivation. `model_seed` still controls
            # the initial action latent for every measured call.
            "sag_coupling_replan_stream_indices": None,
            "sag_coupling_replan_total_seed": None,
            "sag_coupling_replan_idx": 0,
            # The paper latency protocol uses eager inference. Keep the
            # uncompiled path as the reported reference; the compiled
            # CUDA-graph path remains an optional comparison.
            "compile_action_infer": False,
            "sample_index": 0,
        },
        overrides,
    )
    if ("sag_coupling_replan_stream_indices" not in overrides
            and str(result.action_infer_mode).strip().lower() == "sag_coupling"
            and "task_suite_name" in evaluation):
        result.sag_coupling_replan_stream_indices = list(range(8))
    return result


@dataclass(frozen=True)
class SAGCouplingReplanBenchmarkStream:
    """Explicit SAG-Coupling streams for one fixed initial action latent."""

    stream_index: int | None
    process_noise_seed: int | None
    acceptance_seed: int | None


def _resolve_sag_coupling_replan_streams(
    benchmark_cfg: DictConfig,
    artifact_metadata: dict[str, object],
) -> tuple[SAGCouplingReplanBenchmarkStream, ...]:
    raw_indices = benchmark_cfg.get("sag_coupling_replan_stream_indices")
    if raw_indices is None:
        return (SAGCouplingReplanBenchmarkStream(None, None, None),)

    action_infer_mode = str(benchmark_cfg.action_infer_mode).strip().lower()
    if action_infer_mode not in {
        "sag_coupling",
        "sag_coupling_serial",
    }:
        raise ValueError(
            "`sag_coupling_replan_stream_indices` requires a SAG-Coupling action inference mode."
        )

    stream_indices = tuple(int(index) for index in raw_indices)
    if not stream_indices:
        raise ValueError("`sag_coupling_replan_stream_indices` must not be empty.")
    if any(index < 0 for index in stream_indices):
        raise ValueError("`sag_coupling_replan_stream_indices` must be non-negative.")
    if len(set(stream_indices)) != len(stream_indices):
        raise ValueError("`sag_coupling_replan_stream_indices` must not contain duplicates.")

    task_suite = artifact_metadata.get("task_suite")
    task_id = artifact_metadata.get("task_id")
    if not isinstance(task_suite, str) or not task_suite:
        raise ValueError("saved latency input is missing string `task_suite` metadata.")
    if not isinstance(task_id, int):
        raise ValueError("saved latency input is missing integer `task_id` metadata.")

    total_seed = (
        int(benchmark_cfg.model_seed)
        if benchmark_cfg.get("sag_coupling_replan_total_seed") is None
        else int(benchmark_cfg.sag_coupling_replan_total_seed)
    )
    replan_idx = int(benchmark_cfg.get("sag_coupling_replan_idx", 0))
    if replan_idx < 0:
        raise ValueError("`sag_coupling_replan_idx` must be non-negative.")

    streams = []
    for stream_index in stream_indices:
        seeds = derive_sag_coupling_replan_seeds(
            total_seed=total_seed,
            task_suite=task_suite,
            task_id=task_id,
            episode_idx=stream_index,
            replan_idx=replan_idx,
        )
        streams.append(
            SAGCouplingReplanBenchmarkStream(
                stream_index=stream_index,
                process_noise_seed=seeds.process_noise_seed,
                acceptance_seed=seeds.acceptance_seed,
            )
        )
    return tuple(streams)


def _resolve_cuda_device(device_spec: str) -> torch.device:
    """Resolve an unindexed CUDA setting within this process's visible GPUs."""
    device = torch.device(device_spec)
    if device.type != "cuda":
        raise ValueError(f"EVALUATION.device must be CUDA, got {device}")
    if device.index is None:
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    return device


def _serialize_result(result: CudaBenchmarkResult) -> dict[str, object]:
    def stats(samples_ms: tuple[float, ...]) -> dict[str, object]:
        return {
            "samples_ms": list(samples_ms),
            "mean_ms": float(fmean(samples_ms)),
            "std_ms": float(stdev(samples_ms)) if len(samples_ms) > 1 else 0.0,
        }

    return {
        "warmup_count": result.warmup_count,
        "count": len(result.cuda_event_samples_ms),
        "cuda_event_ms": stats(result.cuda_event_samples_ms),
        "host_synchronized_ms": stats(result.host_synchronized_samples_ms),
    }


def _serialize_stage_samples(
    samples_ms: tuple[float, ...],
    *,
    warmup_count: int,
) -> dict[str, object]:
    return {
        "warmup_count": warmup_count,
        "count": len(samples_ms),
        "cuda_event_ms": {
            "samples_ms": list(samples_ms),
            "mean_ms": float(fmean(samples_ms)),
            "std_ms": float(stdev(samples_ms)) if len(samples_ms) > 1 else 0.0,
        },
    }


def _aggregate_paired_results(
    paired_results: list,
    *,
    warmup: int,
) -> tuple[CudaBenchmarkResult, dict[str, dict[str, object]]]:
    overall_result = CudaBenchmarkResult(
        warmup_count=warmup,
        cuda_event_samples_ms=tuple(
            sample
            for result in paired_results
            for sample in result.overall.cuda_event_samples_ms
        ),
        host_synchronized_samples_ms=tuple(
            sample
            for result in paired_results
            for sample in result.overall.host_synchronized_samples_ms
        ),
    )
    paired_stage_results = {
        name: _serialize_stage_samples(
            tuple(
                sample
                for result in paired_results
                for sample in result.stage_samples_ms[name]
            ),
            warmup_count=warmup,
        )
        for name in ("vae_encode", "visual", "action")
    }
    return overall_result, paired_stage_results


def _serialize_paired_metrics(
    overall_result: CudaBenchmarkResult,
    paired_stage_results: dict[str, dict[str, object]],
) -> dict[str, object]:
    return {
        "vae_encode": paired_stage_results["vae_encode"],
        "visual": paired_stage_results["visual"],
        "action": paired_stage_results["action"],
        "overall": _serialize_result(overall_result),
    }


def _phase_metric_summary(values: list[float]) -> dict[str, float | int]:
    ordered = sorted(values)
    return {
        "count": len(values),
        "mean_ms": float(fmean(values)),
        "median_ms": float(median(values)),
        "p95_ms": float(ordered[ceil(0.95 * len(ordered)) - 1]),
    }


def _summarize_sag_coupling_phase_samples(
    samples: list[dict[str, Any]],
) -> list[dict[str, object]]:
    groups: dict[tuple[str, int | None], list[dict[str, Any]]] = {}
    for sample in samples:
        key = (str(sample["name"]), sample.get("batch_size"))
        groups.setdefault(key, []).append(sample)

    summaries = []
    for (name, batch_size), values in sorted(
        groups.items(), key=lambda item: (item[0][0], -1 if item[0][1] is None else item[0][1])
    ):
        cpu_values = [float(value["cpu_elapsed_ms"]) for value in values]
        cuda_values = [
            float(value["cuda_event_ms"])
            for value in values
            if value.get("cuda_event_ms") is not None
        ]
        summaries.append(
            {
                "name": name,
                "batch_size": batch_size,
                "cpu_elapsed_ms": _phase_metric_summary(cpu_values),
                "cuda_event_ms": _phase_metric_summary(cuda_values) if cuda_values else None,
            }
        )
    return summaries


def _instrumentation_effect(
    unprofiled: dict[str, object],
    instrumented: dict[str, object],
) -> dict[str, float]:
    unprofiled_mean = float(unprofiled["mean_ms"])
    instrumented_mean = float(instrumented["mean_ms"])
    return {
        "unprofiled_mean_ms": unprofiled_mean,
        "instrumented_mean_ms": instrumented_mean,
        "delta_ms": instrumented_mean - unprofiled_mean,
        "relative_percent": (
            0.0 if unprofiled_mean == 0.0 else 100.0 * (instrumented_mean / unprofiled_mean - 1.0)
        ),
    }


def _sag_coupling_signature(result: dict[str, object]) -> tuple[torch.Tensor, object]:
    action = result.get("action")
    if not isinstance(action, torch.Tensor):
        raise RuntimeError("SAG-Coupling timing benchmark did not return an action tensor.")
    return action.detach().clone(), result.get("sag_coupling_stats")


def _prepare_gpu_samples(
    artifact: LatencySampleArtifact,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> list[dict[str, torch.Tensor]]:
    return [
        {
            "image": sample["image"].unsqueeze(0).to(device=device, dtype=dtype),
            "proprio": sample["proprio"].unsqueeze(0).to(device=device, dtype=dtype),
        }
        for sample in artifact.samples
    ]


def _run_metric(
    name: str,
    fn: Callable[[], object],
    *,
    warmup: int,
    iterations: int,
) -> CudaBenchmarkResult:
    result = run_cuda_benchmark(fn, warmup=warmup, iterations=iterations)
    print(
        f"{name}: event={result.cuda_event_mean_ms:.3f} +/- {result.cuda_event_std_ms:.3f} ms, "
        f"host={result.host_synchronized_mean_ms:.3f} +/- "
        f"{result.host_synchronized_std_ms:.3f} ms"
    )
    return result


@hydra.main(config_path="../configs", config_name="sim_libero.yaml", version_base="1.3")
def main(cfg: DictConfig) -> None:
    benchmark_cfg = _benchmark_config(cfg)
    if benchmark_cfg.sample_path is None:
        raise ValueError("LATENCY_BENCHMARK.sample_path must point to a captured .pt artifact.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for CUDA Event latency measurement.")

    device = _resolve_cuda_device(str(cfg.EVALUATION.device))
    torch.cuda.set_device(device)
    set_global_seed(int(benchmark_cfg.model_seed), get_worker_init_fn=False)
    model_dtype = {
        "no": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[str(cfg.mixed_precision)]
    model = instantiate(cfg.model, model_dtype=model_dtype, device=str(device))
    if cfg.ckpt is None:
        raise ValueError("cfg.ckpt must be set.")
    model.load_checkpoint(str(cfg.ckpt))
    model = model.to(device).eval()

    artifact = load_latency_samples(str(benchmark_cfg.sample_path))
    gpu_samples = _prepare_gpu_samples(artifact, device=device, dtype=model.torch_dtype)
    sample_index = int(benchmark_cfg.sample_index)
    if not 0 <= sample_index < len(gpu_samples):
        raise ValueError(
            f"LATENCY_BENCHMARK.sample_index must be in [0, {len(gpu_samples) - 1}], "
            f"got {sample_index}"
        )
    selected_sample = gpu_samples[sample_index]
    expected_shape = tuple(int(value) for value in artifact.metadata["input_shape"])
    if tuple(selected_sample["image"].shape[1:]) != expected_shape:
        raise ValueError("saved input shape does not match artifact metadata")
    if int(selected_sample["proprio"].shape[1]) != int(artifact.metadata["proprio_dim"]):
        raise ValueError("saved proprio dimension does not match artifact metadata")

    task_description = artifact.metadata.get("task_description")
    if not isinstance(task_description, str) or not task_description:
        raise ValueError("saved latency samples must include task_description metadata")
    context, context_mask = model.encode_prompt(DEFAULT_PROMPT.format(task=task_description))
    torch.cuda.synchronize(device)

    action_horizon = (
        int(cfg.data.train.num_frames) - 1
        if benchmark_cfg.action_horizon is None
        else int(benchmark_cfg.action_horizon)
    )
    num_inference_steps = (
        int(cfg.eval_num_inference_steps)
        if benchmark_cfg.num_inference_steps is None
        else int(benchmark_cfg.num_inference_steps)
    )
    warmup = int(benchmark_cfg.warmup)
    iterations = int(benchmark_cfg.iterations)
    compile_action_infer = bool(benchmark_cfg.compile_action_infer)
    action_infer_mode = str(benchmark_cfg.action_infer_mode)
    sag_residual_threshold = float(benchmark_cfg.sag_residual_threshold)
    sag_residual_window_size = int(benchmark_cfg.sag_residual_window_size)
    sag_coupling_lambda = float(benchmark_cfg.sag_coupling_lambda)
    sag_coupling_window_size = int(benchmark_cfg.sag_coupling_window_size)
    sag_coupling_draft_mode = str(benchmark_cfg.sag_coupling_draft_mode)
    sag_coupling_reuse_rejected_clean_action = bool(
        benchmark_cfg.sag_coupling_reuse_rejected_clean_action
    )
    sag_coupling_execution_timing = bool(benchmark_cfg.sag_coupling_execution_timing)
    model_seed = int(benchmark_cfg.model_seed)
    rand_device = str(cfg.EVALUATION.rand_device)
    random_streams = _resolve_sag_coupling_replan_streams(benchmark_cfg, artifact.metadata)
    if sag_coupling_execution_timing and str(action_infer_mode).strip().lower() not in _SAG_COUPLING_MODES:
        raise ValueError(
            "`sag_coupling_execution_timing=true` requires a SAG-Coupling action inference mode."
        )

    last_action_output: torch.Tensor | None = None
    last_sag_residual_stats: dict[str, object] | None = None
    last_sag_coupling_stats: dict[str, object] | None = None

    def run_overall(
        stage_span: Callable[[str], object],
        random_stream: SAGCouplingReplanBenchmarkStream,
        execution_timing: SAGCouplingExecutionTiming | None = None,
        *,
        record_last: bool = True,
    ) -> dict[str, object]:
        nonlocal last_action_output, last_sag_residual_stats, last_sag_coupling_stats
        result = model.infer_action(
            prompt=None,
            context=context,
            context_mask=context_mask,
            input_image=selected_sample["image"],
            proprio=selected_sample["proprio"],
            action_horizon=action_horizon,
            num_inference_steps=num_inference_steps,
            sigma_shift=(
                None
                if cfg.EVALUATION.sigma_shift is None
                else float(cfg.EVALUATION.sigma_shift)
            ),
            seed=model_seed,
            rand_device=rand_device,
            compile_action_infer=compile_action_infer,
            action_infer_mode=action_infer_mode,
            sag_residual_threshold=sag_residual_threshold,
            sag_residual_window_size=sag_residual_window_size,
            sag_coupling_lambda=sag_coupling_lambda,
            sag_coupling_lambda_last_step=(
                None
                if benchmark_cfg.sag_coupling_lambda_last_step is None
                else float(benchmark_cfg.sag_coupling_lambda_last_step)
            ),
            sag_coupling_window_size=sag_coupling_window_size,
            sag_coupling_draft_mode=sag_coupling_draft_mode,
            sag_coupling_reuse_rejected_clean_action=sag_coupling_reuse_rejected_clean_action,
            sag_coupling_process_noise_seed=random_stream.process_noise_seed,
            sag_coupling_acceptance_seed=random_stream.acceptance_seed,
            sag_coupling_execution_timing=execution_timing,
            stage_span=stage_span,
        )
        if record_last:
            last_action_output = result["action"]
            last_sag_residual_stats = result.get("sag_residual_stats")
            last_sag_coupling_stats = result.get("sag_coupling_stats")
        return result

    stream_runs = []
    paired_results = []
    unprofiled_signatures: list[tuple[torch.Tensor, object]] = []

    def collect_unprofiled_signature(result: dict[str, object]) -> None:
        unprofiled_signatures.append(_sag_coupling_signature(result))

    for random_stream in random_streams:
        paired_result = run_cuda_paired_benchmark(
            lambda stage_span, active_stream=random_stream: run_overall(
                stage_span, active_stream
            ),
            warmup=warmup,
            iterations=iterations,
            after_measurement=(
                collect_unprofiled_signature if sag_coupling_execution_timing else None
            ),
        )
        if last_action_output is None:
            raise RuntimeError("Action benchmark returned no output tensor.")
        expected_action_shape = (action_horizon, int(model.action_expert.action_dim))
        if tuple(last_action_output.shape) != expected_action_shape:
            raise ValueError(
                f"Action output shape must be {expected_action_shape}, "
                f"got {tuple(last_action_output.shape)}"
            )
        if last_action_output.device.type != "cpu":
            raise ValueError(
                "Action output must be materialized on CPU after the timed call, "
                f"got {last_action_output.device}"
            )
        if not bool(torch.isfinite(last_action_output).all().item()):
            raise ValueError("Action output contains non-finite values.")

        stream_runs.append(
            {
                "stream_index": random_stream.stream_index,
                "episode_idx": random_stream.stream_index,
                "replan_idx": int(benchmark_cfg.sag_coupling_replan_idx),
                "process_noise_seed": random_stream.process_noise_seed,
                "acceptance_seed": random_stream.acceptance_seed,
                "sag_residual_stats": last_sag_residual_stats,
                "sag_coupling_stats": last_sag_coupling_stats,
                "metrics": {
                    "vae_encode": _serialize_stage_samples(
                        paired_result.stage_samples_ms["vae_encode"], warmup_count=warmup
                    ),
                    "visual": _serialize_stage_samples(
                        paired_result.stage_samples_ms["visual"], warmup_count=warmup
                    ),
                    "action": _serialize_stage_samples(
                        paired_result.stage_samples_ms["action"], warmup_count=warmup
                    ),
                    "overall": _serialize_result(paired_result.overall),
                },
            }
        )
        paired_results.append(paired_result)

    overall_result = CudaBenchmarkResult(
        warmup_count=warmup,
        cuda_event_samples_ms=tuple(
            sample
            for result in paired_results
            for sample in result.overall.cuda_event_samples_ms
        ),
        host_synchronized_samples_ms=tuple(
            sample
            for result in paired_results
            for sample in result.overall.host_synchronized_samples_ms
        ),
    )
    paired_stage_results = {
        name: _serialize_stage_samples(
            tuple(
                sample
                for result in paired_results
                for sample in result.stage_samples_ms[name]
            ),
            warmup_count=warmup,
        )
        for name in ("vae_encode", "visual", "action")
    }
    unprofiled_metrics = _serialize_paired_metrics(overall_result, paired_stage_results)
    for name, result in paired_stage_results.items():
        stats = result["cuda_event_ms"]
        print(
            f"{name}: event={stats['mean_ms']:.3f} +/- "
            f"{stats['std_ms']:.3f} ms (paired)"
        )
    print(
        f"Overall: event={overall_result.cuda_event_mean_ms:.3f} +/- "
        f"{overall_result.cuda_event_std_ms:.3f} ms, "
        f"host={overall_result.host_synchronized_mean_ms:.3f} +/- "
        f"{overall_result.host_synchronized_std_ms:.3f} ms"
    )

    sag_coupling_execution_timing_diagnostic: dict[str, object] | None = None
    if sag_coupling_execution_timing:
        instrumented_results = []
        instrumented_signatures: list[tuple[torch.Tensor, object]] = []
        phase_samples: list[dict[str, Any]] = []
        measurement_index = 0

        for random_stream in random_streams:
            def run_instrumented(
                stage_span: Callable[[str], object],
                active_stream: SAGCouplingReplanBenchmarkStream = random_stream,
            ) -> dict[str, object]:
                execution_timing = SAGCouplingExecutionTiming()
                result = run_overall(
                    stage_span,
                    active_stream,
                    execution_timing,
                    record_last=False,
                )
                result["_sag_coupling_execution_timing"] = execution_timing
                return result

            def collect_instrumented(result: dict[str, object]) -> None:
                nonlocal measurement_index
                execution_timing = result.get("_sag_coupling_execution_timing")
                if not isinstance(execution_timing, SAGCouplingExecutionTiming):
                    raise RuntimeError("SAG-Coupling execution timing collector is missing.")
                timing_report = execution_timing.summarize_after_synchronize()
                raw_samples = timing_report["samples"]
                if not isinstance(raw_samples, list):
                    raise RuntimeError("SAG-Coupling execution timing samples are malformed.")
                for sample in raw_samples:
                    if not isinstance(sample, dict):
                        raise RuntimeError("SAG-Coupling execution timing sample is malformed.")
                    phase_samples.append(
                        {
                            "stream_index": random_stream.stream_index,
                            "measurement_index": measurement_index,
                            **sample,
                        }
                    )
                instrumented_signatures.append(_sag_coupling_signature(result))
                measurement_index += 1

            instrumented_results.append(
                run_cuda_paired_benchmark(
                    run_instrumented,
                    warmup=warmup,
                    iterations=iterations,
                    after_measurement=collect_instrumented,
                )
            )

        if len(unprofiled_signatures) != len(instrumented_signatures):
            raise RuntimeError("SAG-Coupling timing comparison has mismatched formal sample counts.")
        action_outputs_equal = all(
            torch.equal(unprofiled[0], instrumented[0])
            for unprofiled, instrumented in zip(unprofiled_signatures, instrumented_signatures)
        )
        sag_coupling_stats_equal = all(
            unprofiled[1] == instrumented[1]
            for unprofiled, instrumented in zip(unprofiled_signatures, instrumented_signatures)
        )
        if not action_outputs_equal or not sag_coupling_stats_equal:
            raise RuntimeError(
                "SAG-Coupling execution timing changed an action output or sampler statistics."
            )

        instrumented_overall, instrumented_stages = _aggregate_paired_results(
            instrumented_results,
            warmup=warmup,
        )
        instrumented_metrics = _serialize_paired_metrics(
            instrumented_overall,
            instrumented_stages,
        )
        unprofiled_action = unprofiled_metrics["action"]
        instrumented_action = instrumented_metrics["action"]
        unprofiled_overall = unprofiled_metrics["overall"]
        instrumented_overall_metric = instrumented_metrics["overall"]
        sag_coupling_execution_timing_diagnostic = {
            "enabled": True,
            "event_read_boundary": "after the paired benchmark outer CUDA Event synchronizes",
            "instrumented_phase_samples": phase_samples,
            "phase_summary": _summarize_sag_coupling_phase_samples(phase_samples),
            "unprofiled_metrics": unprofiled_metrics,
            "instrumented_metrics": instrumented_metrics,
            "instrumentation_effect": {
                "action_cuda_event_ms": _instrumentation_effect(
                    unprofiled_action["cuda_event_ms"],
                    instrumented_action["cuda_event_ms"],
                ),
                "overall_cuda_event_ms": _instrumentation_effect(
                    unprofiled_overall["cuda_event_ms"],
                    instrumented_overall_metric["cuda_event_ms"],
                ),
                "overall_host_synchronized_ms": _instrumentation_effect(
                    unprofiled_overall["host_synchronized_ms"],
                    instrumented_overall_metric["host_synchronized_ms"],
                ),
            },
            "equivalence": {
                "formal_sample_count": len(unprofiled_signatures),
                "action_outputs_equal": action_outputs_equal,
                "sag_coupling_stats_equal": sag_coupling_stats_equal,
            },
        }

    action_output_shape = list(last_action_output.shape)
    action_output_device = str(last_action_output.device)
    action_output_finite = bool(torch.isfinite(last_action_output).all().item())

    report = {
        "timing_protocol": "cuda_event_paired_stages_v3",
        "captured_input_path": str(Path(benchmark_cfg.sample_path).resolve()),
        "captured_input_metadata": artifact.metadata,
        "environment": {
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "python": platform.python_version(),
        },
        "workload": {
            "dtype": str(model.torch_dtype),
            "model_seed": model_seed,
            "action_horizon": action_horizon,
            "num_inference_steps": num_inference_steps,
            "sigma_shift": float(cfg.EVALUATION.sigma_shift) if cfg.EVALUATION.sigma_shift is not None else None,
            "compile_action_infer": compile_action_infer,
            "action_infer_mode": action_infer_mode,
            "sag_residual_threshold": sag_residual_threshold,
            "sag_residual_window_size": sag_residual_window_size,
            "sag_coupling_lambda": sag_coupling_lambda,
            "sag_coupling_lambda_last_step": (
                None
                if benchmark_cfg.sag_coupling_lambda_last_step is None
                else float(benchmark_cfg.sag_coupling_lambda_last_step)
            ),
            "sag_coupling_window_size": sag_coupling_window_size,
            "sag_coupling_draft_mode": sag_coupling_draft_mode,
            "sag_coupling_reuse_rejected_clean_action": sag_coupling_reuse_rejected_clean_action,
            "sag_coupling_execution_timing": sag_coupling_execution_timing,
            "sag_coupling_replan_stream_indices": [
                stream.stream_index for stream in random_streams
            ],
            "sag_coupling_replan_total_seed": (
                model_seed
                if benchmark_cfg.get("sag_coupling_replan_total_seed") is None
                else int(benchmark_cfg.sag_coupling_replan_total_seed)
            ),
            "sag_coupling_replan_idx": int(benchmark_cfg.sag_coupling_replan_idx),
            "initial_action_seed": model_seed,
            "sample_index": sample_index,
            "text_encoding_included": False,
            "image_preprocessing_included": False,
            "action_postprocessing_included": False,
        },
        "boundaries": {
            "vae_encode": "prepared GPU image -> VAE latent",
            "visual": "prepared VAE latent/text/proprio -> visual context and reusable K/V cache",
            "action": f"prepared visual K/V cache -> action noise, {num_inference_steps} denoise/scheduler steps, raw CPU action",
            "overall": "prepared GPU image/text/proprio -> model.infer_action -> raw CPU action",
        },
        "paired_components": paired_stage_results,
        "action_output": {
            "shape": action_output_shape,
            "device": action_output_device,
            "dtype": str(last_action_output.dtype),
            "finite": action_output_finite,
        },
        "sag_residual_stats": last_sag_residual_stats,
        "sag_coupling_stats": last_sag_coupling_stats,
        "sag_coupling_replan_stream_runs": stream_runs,
        "metrics": unprofiled_metrics,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if sag_coupling_execution_timing_diagnostic is not None:
        report["sag_coupling_execution_timing_diagnostic"] = sag_coupling_execution_timing_diagnostic
    output_path = Path(str(benchmark_cfg.output_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Saved latency report to {output_path.resolve()}")


if __name__ == "__main__":
    main()
