from __future__ import annotations

import unittest

import torch

from fastwam.models.wan22.fastwam import FastWAM


class _FakeActionExpert:
    def prepare(self, *, action_tokens, timestep, context, context_mask):
        del timestep, context, context_mask
        return action_tokens, torch.zeros_like(action_tokens), torch.zeros(
            action_tokens.shape[0], 6, 1
        ), torch.zeros(action_tokens.shape[0], 2, 1), torch.ones(
            action_tokens.shape[0], action_tokens.shape[1], 2, dtype=torch.bool
        ), torch.zeros(action_tokens.shape[1], 1, 2)

    def post(self, tokens):
        return tokens


class _FakeMoT:
    def __init__(self):
        self.cache_batch_sizes: list[tuple[int, int]] = []

    def forward_action_with_video_cache_tensor(
        self,
        *,
        action_tokens,
        action_freqs,
        action_t_mod,
        action_context,
        action_context_mask,
        video_cache_k,
        video_cache_v,
        action_attention_mask,
    ):
        del action_freqs, action_t_mod, action_context, action_context_mask, action_attention_mask
        self.cache_batch_sizes.append((video_cache_k[0].shape[0], video_cache_v[0].shape[0]))
        return action_tokens


class SAGResidualBatchExpansionTest(unittest.TestCase):
    def test_singleton_visual_context_is_expanded_for_two_target_states(self) -> None:
        model = FastWAM.__new__(FastWAM)
        model.action_expert = _FakeActionExpert()
        model.mot = _FakeMoT()
        latents = torch.zeros((2, 3, 1), dtype=torch.float32)
        timestep = torch.tensor([2.0, 1.0])
        context = torch.zeros((1, 4, 1), dtype=torch.float32)
        context_mask = torch.ones((1, 4), dtype=torch.bool)
        cache_k = [torch.zeros((1, 5, 1), dtype=torch.float32)]
        cache_v = [torch.zeros((1, 5, 1), dtype=torch.float32)]
        attention_mask = torch.ones((3, 6), dtype=torch.bool)

        output = model._denoise_action_with_video_cache(
            latents_action=latents,
            timestep_action=timestep,
            context=context,
            context_mask=context_mask,
            video_cache_k=cache_k,
            video_cache_v=cache_v,
            action_attention_mask=attention_mask,
        )

        self.assertEqual(tuple(output.shape), (2, 3, 1))
        self.assertEqual(model.mot.cache_batch_sizes, [(2, 2)])


if __name__ == "__main__":
    unittest.main()
