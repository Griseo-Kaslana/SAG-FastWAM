from __future__ import annotations

import ast
import unittest
from pathlib import Path

from omegaconf import OmegaConf

from fastwam.utils.cuda_latency_benchmark import CudaBenchmarkResult, CudaPairedBenchmarkResult
from fastwam.utils.sag_coupling_randomness import derive_sag_coupling_replan_seeds


class LatencyBenchmarkScriptTest(unittest.TestCase):
    def test_benchmark_defaults_to_uncompiled_action_path(self) -> None:
        source = Path("scripts/benchmark_fastwam_latency.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        defaults = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and node.value == "compile_action_infer"
        ]
        self.assertTrue(defaults)
        self.assertIn('"compile_action_infer": False', source)

    def test_benchmark_uses_one_fixed_saved_sample_for_every_metric(self) -> None:
        source = Path("scripts/benchmark_fastwam_latency.py").read_text(encoding="utf-8")
        self.assertIn('"sample_index": 0', source)
        self.assertIn("selected_sample = gpu_samples[sample_index]", source)
        self.assertNotIn("class _RoundRobin", source)

    def test_report_keeps_cuda_event_and_host_synchronized_statistics_separate(self) -> None:
        source = Path("scripts/benchmark_fastwam_latency.py").read_text(encoding="utf-8")
        ast.parse(source)
        self.assertIn('"cuda_event_ms"', source)
        self.assertIn('"host_synchronized_ms"', source)

    def test_action_result_is_validated_as_a_cpu_action_tensor(self) -> None:
        source = Path("scripts/benchmark_fastwam_latency.py").read_text(encoding="utf-8")
        self.assertIn("action_output_shape", source)
        self.assertIn("action_output_device", source)
        self.assertIn('"action_output"', source)

    def test_report_uses_paired_stage_measurements_from_one_infer_call(self) -> None:
        benchmark_source = Path("scripts/benchmark_fastwam_latency.py").read_text(encoding="utf-8")
        model_source = Path("src/fastwam/models/wan22/fastwam.py").read_text(encoding="utf-8")
        self.assertIn("run_cuda_paired_benchmark", benchmark_source)
        self.assertIn('"paired_components"', benchmark_source)
        self.assertIn("stage_span", model_source)

    def test_unindexed_cuda_device_resolves_to_current_visible_gpu(self) -> None:
        source = Path("scripts/benchmark_fastwam_latency.py").read_text(encoding="utf-8")
        self.assertIn("def _resolve_cuda_device", source)
        self.assertIn("torch.cuda.current_device()", source)
        self.assertIn("device = _resolve_cuda_device", source)

    def test_benchmark_records_sag_coupling_configuration_and_stats(self) -> None:
        source = Path("scripts/benchmark_fastwam_latency.py").read_text(encoding="utf-8")
        self.assertIn('evaluation.get("sag_coupling_lambda", 0.1)', source)
        self.assertIn('evaluation.get("sag_coupling_window_size", 4)', source)
        self.assertIn('evaluation.get("sag_coupling_draft_mode", "frozen_clean_action")', source)
        self.assertIn("sag_coupling_lambda=sag_coupling_lambda", source)
        self.assertIn("sag_coupling_window_size=sag_coupling_window_size", source)
        self.assertIn("sag_coupling_draft_mode=sag_coupling_draft_mode", source)
        self.assertIn('"sag_coupling_stats": last_sag_coupling_stats', source)

    def test_sag_coupling_execution_timing_is_opt_in_and_reports_paired_diagnostics(self) -> None:
        source = Path("scripts/benchmark_fastwam_latency.py").read_text(encoding="utf-8")

        self.assertIn('"sag_coupling_execution_timing": False', source)
        self.assertIn("SAGCouplingExecutionTiming", source)
        self.assertIn("after_measurement=", source)
        self.assertIn('"sag_coupling_execution_timing_diagnostic"', source)
        self.assertIn('"instrumentation_effect"', source)
        self.assertIn('"action_outputs_equal"', source)
        self.assertIn('"sag_coupling_stats_equal"', source)
        self.assertIn(
            "unprofiled_metrics = _serialize_paired_metrics(overall_result, paired_stage_results)",
            source,
        )

    def test_aggregate_paired_results_preserves_all_stage_samples(self) -> None:
        from scripts.benchmark_fastwam_latency import _aggregate_paired_results

        paired = CudaPairedBenchmarkResult(
            warmup_count=1,
            overall=CudaBenchmarkResult(
                warmup_count=1,
                cuda_event_samples_ms=(10.0, 12.0),
                host_synchronized_samples_ms=(11.0, 13.0),
            ),
            stage_samples_ms={
                "vae_encode": (1.0, 2.0),
                "visual": (3.0, 4.0),
                "action": (5.0, 6.0),
            },
        )

        overall, stages = _aggregate_paired_results([paired], warmup=1)

        self.assertEqual(overall.cuda_event_samples_ms, (10.0, 12.0))
        self.assertEqual(overall.host_synchronized_samples_ms, (11.0, 13.0))
        self.assertEqual(stages["action"]["cuda_event_ms"]["samples_ms"], [5.0, 6.0])

    def test_benchmark_derives_sag_coupling_streams_without_changing_initial_action_seed(self) -> None:
        from scripts.benchmark_fastwam_latency import _resolve_sag_coupling_replan_streams

        benchmark_cfg = OmegaConf.create(
            {
                "model_seed": 42,
                "action_infer_mode": "sag_coupling",
                "sag_coupling_replan_stream_indices": [0, 7],
            }
        )
        metadata = {"task_suite": "libero_10", "task_id": 3}

        streams = _resolve_sag_coupling_replan_streams(benchmark_cfg, metadata)
        expected = derive_sag_coupling_replan_seeds(
            total_seed=42,
            task_suite="libero_10",
            task_id=3,
            episode_idx=7,
            replan_idx=0,
        )

        self.assertEqual([stream.stream_index for stream in streams], [0, 7])
        self.assertEqual(streams[1].process_noise_seed, expected.process_noise_seed)
        self.assertEqual(streams[1].acceptance_seed, expected.acceptance_seed)
        self.assertEqual(benchmark_cfg.model_seed, 42)


if __name__ == "__main__":
    unittest.main()
