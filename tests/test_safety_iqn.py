"""Upper-tail safety-cost IQN direction, shape, and loss tests."""

from __future__ import annotations

import torch

from acbr_siqn.environment.acbr_env import ACBREnv
from acbr_siqn.policy.model import build_phase2_policy
from acbr_siqn.policy.safety_iqn import (
    empirical_lower_tail_cvar,
    empirical_upper_tail_cvar,
    quantile_huber_loss,
    sample_lower_tail_taus,
    sample_upper_tail_taus,
)
from acbr_siqn.policy.shared_encoder import SceneTensorizer
from acbr_siqn.utils.config import load_config
from tests.conftest import PHASE2_CONFIG


def test_safety_iqn_quantile_shapes_are_correct() -> None:
    config = load_config(PHASE2_CONFIG)
    env = ACBREnv(config, seed=23)
    observation, _ = env.reset(seed=23)
    tensorizer = SceneTensorizer(config["observation"])
    policy = build_phase2_policy(config, tensorizer)
    inputs = tensorizer.batch([observation, observation, observation])
    quantiles, taus = policy.safety_quantiles(inputs)
    assert quantiles.shape == (3, config["safety_iqn"]["default_num_tau"], 15)
    assert taus.shape == (3, config["safety_iqn"]["default_num_tau"], 1)
    assert torch.isfinite(quantiles).all()


def test_upper_tail_taus_use_required_formula_and_interval() -> None:
    beta = 0.9
    first_generator = torch.Generator().manual_seed(12)
    actual = sample_upper_tail_taus(4, 32, beta, generator=first_generator)
    second_generator = torch.Generator().manual_seed(12)
    expected = beta + (1.0 - beta) * torch.rand(
        4, 32, 1, generator=second_generator
    )
    assert torch.equal(actual, expected)
    assert float(actual.min()) >= beta
    assert float(actual.max()) <= 1.0


def test_lower_and_upper_tail_directions_cannot_be_confused() -> None:
    beta = 0.75
    upper = sample_upper_tail_taus(
        64, 64, beta, generator=torch.Generator().manual_seed(5)
    )
    lower = sample_lower_tail_taus(
        64, 64, beta, generator=torch.Generator().manual_seed(5)
    )
    assert float(upper.min()) >= beta
    assert float(lower.max()) <= 1.0 - beta
    assert float(upper.mean()) > float(lower.mean())

    costs = torch.tensor([0.0, 1.0, 2.0, 100.0])
    assert empirical_upper_tail_cvar(costs, beta) == 100.0
    assert empirical_lower_tail_cvar(costs, beta) == 0.0


def test_more_dangerous_cost_samples_have_larger_upper_tail_cvar() -> None:
    samples = torch.tensor(
        [[0.0, 0.1, 0.2, 0.3], [0.0, 1.0, 4.0, 10.0]]
    )
    cvar = empirical_upper_tail_cvar(samples, beta=0.5, dim=1)
    assert cvar[1] > cvar[0]


def test_distributional_quantile_loss_is_finite_and_differentiable() -> None:
    predicted = torch.randn(4, 8, 1, requires_grad=True)
    target = torch.randn(4, 8, 1)
    taus = torch.rand(4, 8, 1)
    loss = quantile_huber_loss(predicted, target, taus, kappa=1.0)
    assert torch.isfinite(loss)
    loss.backward()
    assert predicted.grad is not None
    assert torch.isfinite(predicted.grad).all()
