from __future__ import annotations

import unittest

import torch

from fastwam.models.wan22.sag_residual import sag_residual_sample


class SAGResidualSampleTest(unittest.TestCase):
    def _run(self, predictor, threshold=0.1, initial_velocity=1.0):
        initial = torch.zeros((1, 1, 1), dtype=torch.float32)
        timesteps = torch.tensor([2.0, 1.0], dtype=torch.float32)
        deltas = torch.tensor([-0.5, -0.5], dtype=torch.float32)
        batches: list[int] = []

        def wrapped(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            batches.append(int(states.shape[0]))
            return predictor(states, times)

        output, stats = sag_residual_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=wrapped,
            residual_threshold=threshold,
            initial_velocity=torch.full_like(initial, initial_velocity),
        )
        return output, stats, batches

    def test_accepts_both_candidates_and_advances_two_steps(self) -> None:
        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            del times
            return torch.ones_like(states)

        output, stats, batches = self._run(predictor)

        self.assertTrue(torch.equal(output, torch.tensor([[[-1.0]]])))
        self.assertEqual(batches, [2])
        self.assertEqual(stats["accepted_steps"], 2)
        self.assertEqual(stats["rejected_steps"], 0)

    def test_rejects_first_candidate_and_restarts_from_target_state(self) -> None:
        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            del times
            return torch.full_like(states, 2.0)

        output, stats, batches = self._run(predictor)

        self.assertTrue(torch.equal(output, torch.tensor([[[-2.0]]])))
        self.assertEqual(batches, [2, 1])
        self.assertEqual(stats["accepted_steps"], 1)
        self.assertEqual(stats["rejected_steps"], 1)
        self.assertEqual(stats["target_steps"], 3)

    def test_accepts_first_candidate_and_recovers_second_with_target_euler(self) -> None:
        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            del times
            output = torch.ones_like(states)
            output[1] = 3.0
            return output

        output, stats, batches = self._run(predictor)

        self.assertTrue(torch.equal(output, torch.tensor([[[-2.0]]])))
        self.assertEqual(batches, [2])
        self.assertEqual(stats["accepted_steps"], 1)
        self.assertEqual(stats["rejected_steps"], 1)
        self.assertEqual(stats["target_steps"], 2)

    def test_computes_tail_step_with_one_target_call(self) -> None:
        initial = torch.zeros((1, 1, 1), dtype=torch.float32)
        timesteps = torch.tensor([1.0], dtype=torch.float32)
        deltas = torch.tensor([-0.25], dtype=torch.float32)
        calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            calls.append((tuple(states.shape), tuple(times.shape)))
            return torch.ones_like(states)

        output, stats = sag_residual_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=predictor,
            residual_threshold=0.0,
            initial_velocity=torch.ones_like(initial),
        )

        self.assertTrue(torch.equal(output, torch.tensor([[[-0.25]]])))
        self.assertEqual(calls, [((1, 1, 1), (1,))])
        self.assertEqual(stats["target_steps"], 1)

    def test_accepts_all_four_candidates_in_one_window(self) -> None:
        initial = torch.zeros((1, 1, 1), dtype=torch.float32)
        timesteps = torch.tensor([4.0, 3.0, 2.0, 1.0], dtype=torch.float32)
        deltas = torch.full((4,), -0.25, dtype=torch.float32)
        batches: list[int] = []

        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            batches.append(int(states.shape[0]))
            del times
            return torch.ones_like(states)

        output, stats = sag_residual_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=predictor,
            residual_threshold=0.0,
            initial_velocity=torch.ones_like(initial),
            window_size=4,
        )

        self.assertTrue(torch.equal(output, torch.tensor([[[-1.0]]])))
        self.assertEqual(batches, [4])
        self.assertEqual(stats["accepted_steps"], 4)
        self.assertEqual(stats["rejected_steps"], 0)
        self.assertEqual(stats["window_advancements"], [4])

    def test_four_step_window_recovers_at_first_rejection_and_discards_later_candidates(self) -> None:
        initial = torch.zeros((1, 1, 1), dtype=torch.float32)
        timesteps = torch.tensor([4.0, 3.0, 2.0, 1.0], dtype=torch.float32)
        deltas = torch.full((4,), -0.25, dtype=torch.float32)
        batches: list[int] = []

        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            del times
            batches.append(int(states.shape[0]))
            output = torch.ones_like(states)
            output[2:] = 3.0
            return output

        output, stats = sag_residual_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=predictor,
            residual_threshold=0.1,
            initial_velocity=torch.ones_like(initial),
            window_size=4,
        )

        self.assertTrue(torch.equal(output, torch.tensor([[[-1.5]]])))
        self.assertEqual(batches, [4, 1])
        self.assertEqual(stats["accepted_steps"], 2)
        self.assertEqual(stats["rejected_steps"], 2)
        self.assertEqual(stats["window_advancements"], [3, 1])
        self.assertEqual(stats["accepted_prefix_lengths"], [2, 0])


if __name__ == "__main__":
    unittest.main()
