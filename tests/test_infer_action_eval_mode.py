"""The public inference API must disable training-time dropout itself."""

import torch
import pytest

from fastwam.models.wan22.fastwam import FastWAM


@pytest.mark.parametrize("mode", ["base", "sag_residual", "sag_coupling", "sag_coupling_serial"])
def test_infer_action_switches_all_modules_to_eval_before_encoding(mode):
    model = FastWAM.__new__(FastWAM)
    torch.nn.Module.__init__(model)
    model.device, model.torch_dtype = "cpu", torch.float32
    model.text_encoder = torch.nn.Dropout(0.5)
    model.video_expert = torch.nn.Identity()
    model.video_expert.video_attention_mask_mode = "first_frame_causal"
    model._initialize_action_latents = lambda **kw: torch.zeros(1, 2, 1)
    model._encode_input_image_latents_tensor = lambda **kw: kw["input_image"]

    def encode(**kwargs):
        assert not model.training and not model.text_encoder.training
        return model.text_encoder(torch.ones(1, 2, 1))

    model.prepare_action_visual_context = encode
    model.sample_action_from_visual_context = lambda **kw: kw["visual_context"]
    for method in ("sample_action_from_visual_context_sag_residual",
                   "sample_action_from_visual_context_sag_coupling",
                   "sample_action_from_visual_context_sag_coupling_serial"):
        setattr(model, method, lambda **kw: (kw["visual_context"], {}))
    outputs = []
    for _ in range(2):
        model.train()
        outputs.append(model.infer_action(prompt="test", input_image=torch.zeros(1, 3, 16, 16),
                                          action_horizon=2, action_infer_mode=mode)["action"])
    assert torch.equal(outputs[0], torch.ones(1, 2, 1))
    assert torch.equal(outputs[0], outputs[1])
