from __future__ import annotations

import ast
import unittest
from pathlib import Path


class FastWAMLatencySignatureTest(unittest.TestCase):
    def test_infer_action_reuses_the_visual_and_action_benchmark_stages(self) -> None:
        source_path = Path("src/fastwam/models/wan22/fastwam.py")
        source = source_path.read_text(encoding="utf-8")

        self.assertIn("class ActionVisualContext", source)
        self.assertIn("def prepare_action_visual_context(", source)
        self.assertIn("def sample_action_from_visual_context(", source)

        infer_action_source = source[source.index("    def infer_action("):]
        self.assertIn("self.prepare_action_visual_context(", infer_action_source)
        self.assertIn("self.sample_action_from_visual_context(", infer_action_source)

    def test_infer_action_exposes_an_explicit_sag_residual_branch(self) -> None:
        source = Path("src/fastwam/models/wan22/fastwam.py").read_text(encoding="utf-8")
        infer_action_source = source[source.index("    def infer_action("):]
        self.assertIn("action_infer_mode: str = \"base\"", infer_action_source)
        self.assertIn("sag_residual_threshold", infer_action_source)
        self.assertIn("sag_residual_window_size", infer_action_source)
        self.assertIn("sample_action_from_visual_context_sag_residual", infer_action_source)
        self.assertIn("action_infer_mode == \"base\"", infer_action_source)
        self.assertIn("action_infer_mode == \"sag_residual\"", infer_action_source)

    def test_infer_action_exposes_an_explicit_sag_coupling_serial_branch(self) -> None:
        source = Path("src/fastwam/models/wan22/fastwam.py").read_text(encoding="utf-8")
        infer_action_source = source[source.index("    def infer_action("):]
        self.assertIn("sag_coupling_lambda", infer_action_source)
        self.assertIn("sample_action_from_visual_context_sag_coupling_serial", infer_action_source)
        self.assertIn("action_infer_mode == \"sag_coupling_serial\"", infer_action_source)

    def test_infer_action_exposes_an_explicit_sag_coupling_speculative_branch(self) -> None:
        source = Path("src/fastwam/models/wan22/fastwam.py").read_text(encoding="utf-8")
        infer_action_source = source[source.index("    def infer_action("):]
        self.assertIn("sag_coupling_window_size", infer_action_source)
        self.assertIn('sag_coupling_draft_mode: str = "frozen_velocity"', infer_action_source)
        self.assertIn("sag_coupling_reuse_rejected_clean_action", infer_action_source)
        self.assertIn("sample_action_from_visual_context_sag_coupling", infer_action_source)
        self.assertIn("action_infer_mode == \"sag_coupling\"", infer_action_source)

    def test_infer_action_accepts_optional_sag_coupling_execution_timing(self) -> None:
        source = Path("src/fastwam/models/wan22/fastwam.py").read_text(encoding="utf-8")
        infer_action_source = source[source.index("    def infer_action("):]
        self.assertIn("sag_coupling_execution_timing", infer_action_source)
        self.assertIn("action_dit_forward", source)
        self.assertIn("final_action_gpu_to_cpu", source)

    def test_libero_evaluator_forwards_sag_coupling_window_size(self) -> None:
        source = Path("experiments/libero/inference.py").read_text(encoding="utf-8") + Path("experiments/libero/eval_libero_single.py").read_text(encoding="utf-8")
        self.assertIn('"sag_coupling_window_size" in inspect.signature(infer_method).parameters', source)
        self.assertIn('cfg.EVALUATION.get("sag_coupling_window_size", 2)', source)

    def test_libero_evaluator_forwards_sag_coupling_draft_mode(self) -> None:
        source = Path("experiments/libero/inference.py").read_text(encoding="utf-8") + Path("experiments/libero/eval_libero_single.py").read_text(encoding="utf-8")
        self.assertIn('"sag_coupling_draft_mode" in inspect.signature(infer_method).parameters', source)
        self.assertIn('cfg.EVALUATION.get("sag_coupling_draft_mode", "frozen_velocity")', source)

    def test_libero_evaluator_forwards_sag_coupling_rejected_clean_action_reuse(self) -> None:
        source = Path("experiments/libero/inference.py").read_text(encoding="utf-8") + Path("experiments/libero/eval_libero_single.py").read_text(encoding="utf-8")
        self.assertIn(
            '"sag_coupling_reuse_rejected_clean_action" in inspect.signature(infer_method).parameters',
            source,
        )
        self.assertIn('cfg.EVALUATION.get("sag_coupling_reuse_rejected_clean_action", False)', source)

    def test_libero_evaluator_forwards_sag_coupling_lambda(self) -> None:
        source = Path("experiments/libero/inference.py").read_text(encoding="utf-8") + Path("experiments/libero/eval_libero_single.py").read_text(encoding="utf-8")
        self.assertIn('"sag_coupling_lambda" in inspect.signature(infer_method).parameters', source)
        self.assertIn('cfg.EVALUATION.get("sag_coupling_lambda", 0.0)', source)

    def test_libero_evaluator_derives_distinct_sag_coupling_replan_streams(self) -> None:
        source = Path("experiments/libero/inference.py").read_text(encoding="utf-8") + Path("experiments/libero/eval_libero_single.py").read_text(encoding="utf-8")
        self.assertIn("derive_sag_coupling_replan_seeds", source)
        self.assertIn('cfg.EVALUATION.get("sag_coupling_replan_random_streams", False)', source)
        self.assertIn("episode_idx=episode_idx", source)
        self.assertIn("replan_idx=policy_replan_idx", source)
        self.assertIn('"sag_coupling_process_noise_seed"', source)
        self.assertIn('"sag_coupling_acceptance_seed"', source)

    def test_infer_action_has_no_legacy_nested_latency_recorder(self) -> None:
        source_path = Path("src/fastwam/models/wan22/fastwam.py")
        source = source_path.read_text(encoding="utf-8")
        module = ast.parse(source)
        model_class = next(
            node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "FastWAM"
        )
        infer_action = next(
            node
            for node in model_class.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "infer_action"
        )
        argument_names = [argument.arg for argument in infer_action.args.args]

        self.assertNotIn("code_latency_recorder", argument_names)
        self.assertNotIn("latency_recorder", argument_names)

        self.assertNotIn("synchronize", source)
        self.assertNotIn("action_output_to_cpu", source)
        self.assertNotIn("LatencyRecorder", source)
        self.assertIn("prepare_action_visual_context", source)
        self.assertIn("sample_action_from_visual_context", source)
        self.assertNotIn("latency_span(\"model_eval_mode\")", source)
        self.assertNotIn("model_infer_action_compute", source)

    def test_evaluator_caches_static_task_text_for_latency_profile(self) -> None:
        source = Path("experiments/libero/inference.py").read_text(encoding="utf-8") + Path("experiments/libero/eval_libero_single.py").read_text(encoding="utf-8")

        self.assertIn("timing_protocol", source)
        self.assertIn("input_seed", source)
        self.assertNotIn("text_encode_once", source)
        self.assertIn("context=", source)
        self.assertIn("context_mask=", source)


if __name__ == "__main__":
    unittest.main()
