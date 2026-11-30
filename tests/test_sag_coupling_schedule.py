import pytest
import torch

from fastwam.models.wan22.sag_coupling import (
    sag_coupling_serial_sample, sag_coupling_speculative_sample,
)


def sample(sampler, schedule, predictor):
    return sampler(
        initial_state=torch.zeros((1, 2, 1)),
        timesteps=torch.tensor([1000.0, 500.0]),
        deltas=torch.tensor([-0.5, -0.5]),
        target_predictor=predictor,
        noise_strength=0.1,
        noise_strength_schedule=schedule,
    )


@pytest.mark.parametrize("last", [0, -0.1, float("nan"), float("inf"), -float("inf")])
def test_speculative_rejects_invalid_schedule_before_model_call(last):
    def forbidden_predictor(*args):
        pytest.fail("Invalid schedule must fail before model inference")

    with pytest.raises(ValueError, match=r"noise_strength_schedule\[1\].*finite and positive"):
        sample(sag_coupling_speculative_sample, [0.1, last], forbidden_predictor)


@pytest.mark.parametrize("last", [0.1, 0.01])
def test_paper_noise_schedules_remain_finite(last):
    output, _ = sample(sag_coupling_speculative_sample, [0.1, last], lambda states, times: 0.5 * states)
    assert torch.isfinite(output).all()


def test_serial_zero_schedule_still_matches_euler():
    output, _ = sample(sag_coupling_serial_sample, [0, 0], lambda states, times: torch.ones_like(states))
    assert torch.equal(output, torch.full_like(output, -1))


@pytest.mark.parametrize("last", [-0.1, float("nan"), float("inf")])
def test_serial_rejects_nonfinite_or_negative_schedule(last):
    with pytest.raises(ValueError, match="finite and non-negative"):
        sample(sag_coupling_serial_sample, [0.1, last], lambda states, times: states)
