from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from fastwam.models.wan22.fastwam import ActionVisualContext, FastWAM
from fastwam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from fastwam.utils.sag_coupling_randomness import derive_sag_coupling_replan_seeds


class SAGCouplingReplanRandomnessTest(unittest.TestCase):
    def test_derives_reproducible_distinct_streams_for_each_replan_identity(self) -> None:
        common = {
            "total_seed": 42,
            "task_suite": "libero_10",
            "task_id": 3,
            "episode_idx": 7,
            "replan_idx": 11,
        }

        first = derive_sag_coupling_replan_seeds(**common)
        repeated = derive_sag_coupling_replan_seeds(**common)
        next_replan = derive_sag_coupling_replan_seeds(**(common | {"replan_idx": 12}))
        next_episode = derive_sag_coupling_replan_seeds(**(common | {"episode_idx": 8}))
        other_suite = derive_sag_coupling_replan_seeds(**(common | {"task_suite": "libero_goal"}))

        self.assertEqual(first, repeated)
        self.assertNotEqual(first.process_noise_seed, first.acceptance_seed)
        self.assertNotEqual(first, next_replan)
        self.assertNotEqual(first, next_episode)
        self.assertNotEqual(first, other_suite)

    def test_explicit_replan_stream_seeds_override_sag_coupling_generators(self) -> None:
        model = FastWAM.__new__(FastWAM)
        model.device = torch.device("cpu")
        model.infer_action_scheduler = WanContinuousFlowMatchScheduler(shift=1.0)
        visual_context = ActionVisualContext(
            context=torch.zeros((1, 1, 1)),
            context_mask=torch.ones((1, 1), dtype=torch.bool),
            action_attention_mask=torch.ones((1, 1), dtype=torch.bool),
            video_cache_k=[],
            video_cache_v=[],
            denoise_action_with_video_cache=lambda **kwargs: torch.zeros_like(kwargs["latents_action"]),
            compile_action_infer=False,
        )

        with patch("fastwam.models.wan22.fastwam.sag_coupling_speculative_sample") as sampler:
            sampler.return_value = (torch.zeros((1, 2, 1)), {})
            model.sample_action_from_visual_context_sag_coupling(
                visual_context=visual_context,
                action_horizon=2,
                num_inference_steps=2,
                sigma_shift=1.0,
                seed=42,
                rand_device="cpu",
                noise_strength=0.1,
                window_size=2,
                initial_action_latents=torch.zeros((1, 2, 1)),
                process_noise_seed=101,
                acceptance_seed=202,
            )

        kwargs = sampler.call_args.kwargs
        self.assertEqual(kwargs["proposal_noise_generator"].initial_seed(), 101)
        self.assertEqual(kwargs["acceptance_generator"].initial_seed(), 202)

    def test_evaluator_wires_replan_identity_to_explicit_sag_coupling_streams(self) -> None:
        source = Path("experiments/libero/eval_libero_single.py").read_text(encoding="utf-8")
        self.assertIn("derive_sag_coupling_replan_seeds", source)
        self.assertIn('cfg.EVALUATION.get("sag_coupling_replan_random_streams", False)', source)
        self.assertIn("episode_idx=episode_idx", source)
        self.assertIn("replan_idx=policy_replan_idx", source)
        self.assertIn("sag_coupling_process_noise_seed=(", source)
        self.assertIn("sag_coupling_acceptance_seed=sag_coupling_acceptance_seed", source)


if __name__ == "__main__":
    unittest.main()
