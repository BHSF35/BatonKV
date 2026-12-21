import numpy as np
import pytest
import torch

from batonkv.calibration import calibrate, interpolate, policy_from_scores


def test_interpolate_gqa_and_gradient():
    full = torch.arange(1, 5, dtype=torch.float32).view(1, 4, 1, 1)
    restricted = torch.zeros_like(full)
    gates = torch.tensor([0.0, 0.5], requires_grad=True)
    mixed = interpolate(full, restricted, gates)
    torch.testing.assert_close(mixed.flatten(), torch.tensor([0.0, 0.0, 1.5, 2.0]))
    (grad,) = torch.autograd.grad(mixed.sum(), gates)
    torch.testing.assert_close(grad, torch.tensor([3.0, 7.0]))
    with pytest.raises(ValueError):
        interpolate(full, restricted[:, :1], gates)
    with pytest.raises(ValueError):
        interpolate(full, restricted, torch.ones(3))


def test_two_pass_gate_values_and_absolute_gradients():
    observations = []
    parameter = torch.tensor(1.0, requires_grad=True)

    def loss(sign, gates):
        observations.append(gates.detach().clone())
        # Absolute gradients in round one are [6,5,4,1]. Averaging signed
        # gradients would discard a different head and change round two.
        a, b, c, d = gates[0]
        return parameter * (sign * (6 * a + 5 * b) + 4 * c + d + 10 * (1 - d) ** 2 * c)

    with torch.no_grad():
        policy = calibrate({"x": [-1, 1]}, loss, shape=(1, 4), keep=1, anchors=2)
    assert len(observations) == 4
    for initial in observations[:2]:
        torch.testing.assert_close(initial, torch.ones(1, 4))
    for active in observations[2:]:
        torch.testing.assert_close(active, torch.tensor([[1.0, 1.0, 1.0, 0.0]]))
    assert policy.anchors == 2
    # In round two the disabled head has the largest absolute derivative.
    # Its gate must stay disabled when choosing the final set.
    assert policy.mask.tolist() == [[0, 0, 1, 0]]
    assert parameter.grad is None
    assert policy == policy_from_scores(
        {"x": [[6, 5, 4, 1]]}, round2={"x": [[6, 5, 14, 19]]}, keep=1, anchors=2
    )


def test_within_domain_ranks_and_stable_tie_break():
    scores = {"screen": torch.tensor([[0.10, 0.10], [0.20, 0.30]]), "doc": [[400, 0], [0, 200]]}
    first = policy_from_scores(scores, keep=1)
    both = policy_from_scores(scores, keep=2)
    assert first.mask.tolist() == [[1, 0], [0, 0]]
    assert both.mask.tolist() == [[1, 0], [0, 1]]
    # Average rank of the three tied maxima in domain b is below the
    # unique maximum in a. Assigning ordinal ranks would choose a's rival.
    tied = {"a": [[0, 0, 0, 1]], "b": [[1, 1, 1, 0]]}
    assert policy_from_scores(tied, keep=1).mask.tolist() == [[0, 0, 0, 1]]


def test_domain_callbacks_replayed_in_both_rounds():
    samples = {"a": [0.1], "b": [1.0, 2.0]}
    calls = []

    def loss(sample, gates):
        calls.append(sample)
        head = 3 if sample < 1 else 0
        return sample * gates[0, head]

    result = calibrate(samples, loss, shape=(1, 4), keep=2)
    assert result.mask.tolist() == [[1, 0, 0, 1]]
    assert calls == [0.1, 1.0, 2.0] * 2


@pytest.mark.parametrize(
    "scores",
    [{}, {"a": []}, {"a": [[-1.0]]}, {"a": [[np.nan]]}, {"a": [[1]], "b": [[1, 2]]}],
)
def test_invalid_scores(scores):
    with pytest.raises(ValueError):
        policy_from_scores(scores, keep=1)


def test_round_contract():
    with pytest.raises(ValueError, match="same domains"):
        policy_from_scores({"a": [[1]]}, round2={"b": [[1]]}, keep=1)
    with pytest.raises(ValueError, match="eligible"):
        policy_from_scores({"a": [[1, 2]]}, round2={"a": [[1, 2]]}, keep=2)
    with pytest.raises(ValueError, match="matching"):
        policy_from_scores({"a": [[1, 2]]}, round2={"a": [[1]]}, keep=1)


@pytest.mark.parametrize(
    "callback",
    [
        lambda _, g: g.detach().sum(),
        lambda _, g: torch.tensor(1.0, requires_grad=True),
        lambda _, g: g * 2,
        lambda _, g: g.sum() * float("nan"),
        lambda _, g: (g.sum() - 2.0).sqrt(),
    ],
)
def test_invalid_loss_or_gradient(callback):
    with pytest.raises(ValueError):
        calibrate({"a": [0]}, callback, shape=(1, 2), keep=1)


def test_validate_inputs_before_model_call():
    def unexpected(*args):
        pytest.fail("validation should precede the first forward pass")

    with pytest.raises(ValueError):
        calibrate({"a": []}, unexpected, shape=(1, 4), keep=1)
    with pytest.raises(ValueError):
        calibrate({"a": [1]}, unexpected, shape=(1, 4), keep=4)
    with pytest.raises(ValueError):
        calibrate({"a": [1]}, unexpected, shape=(1, 4), keep=1, anchors=0)
    with torch.inference_mode(), pytest.raises(ValueError, match="inference_mode"):
        calibrate({"a": [1]}, unexpected, shape=(1, 4), keep=1)
