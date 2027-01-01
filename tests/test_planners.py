"""Every planner on a cost with a known minimum and on a point mass, and the pieces they are built from."""

import inspect

import pytest
import torch
from torch import Tensor

from jepa_playground.planners import PLANNERS, common, icem

SEARCHES = [name for name in PLANNERS if name != "random"]

LOW, HIGH = torch.tensor([-1.0, -1.0]), torch.tensor([1.0, 1.0])
# three environments, each with its own best plan of three actions; the last wants an action outside the range.
TARGETS = torch.tensor(
    [
        [[0.5, -0.5], [0.0, 0.25], [-0.75, 0.75]],
        [[-0.25, 0.0], [0.9, -0.9], [0.1, 0.2]],
        [[2.0, 0.0], [0.0, 0.0], [0.3, -3.0]],
    ]
)


QUADRATIC_SETTINGS = {"cem": {}, "icem": {}, "mppi": {"std": 0.1, "temperature": 0.01}, "grad": {}}
POINT_MASS_SETTINGS = {"cem": {}, "icem": {}, "mppi": {"std": 0.03, "temperature": 0.001}, "grad": {}}


def quadratic(plans: Tensor) -> Tensor:
    return (plans - TARGETS[:, None]).square().sum(dim=(-1, -2))


def seeded(count: int, first: int = 0) -> list[torch.Generator]:
    return [torch.Generator().manual_seed(first + index) for index in range(count)]


@pytest.mark.parametrize("name", SEARCHES)
def test_a_planner_finds_the_minimum_of_a_quadratic_cost_inside_the_action_range(name: str) -> None:
    plan = PLANNERS[name](quadratic, 3, LOW, HIGH, None, seeded(3), num_envs=3, **QUADRATIC_SETTINGS[name])

    assert plan.shape == (3, 3, 2)
    torch.testing.assert_close(plan, TARGETS.clamp(-1, 1), atol=0.05, rtol=0)


@pytest.mark.parametrize("name", SEARCHES)
def test_a_planner_moves_point_masses_to_their_goals(name: str) -> None:
    generators = seeded(4)
    positions = torch.rand(4, 2, generator=generators[0])
    goals = torch.rand(4, 2, generator=generators[0])
    limit = torch.full((2,), 0.1)
    plan = None

    for _ in range(12):

        def distance(plans: Tensor, positions: Tensor = positions) -> Tensor:
            """The squared distance to the goal after each action, summed, so the first action already counts."""

            path = positions[:, None, None] + plans.cumsum(dim=2)  # [B, S, H, 2]
            return (path - goals[:, None, None]).square().sum(dim=(-1, -2))

        plan = PLANNERS[name](distance, 3, -limit, limit, plan, generators, num_envs=4, **POINT_MASS_SETTINGS[name])
        assert plan.abs().max() <= 0.1
        positions = positions + plan[:, 0]
        plan = plan[:, 1:]  # the rest of the plan is where the next search starts

    assert ((positions - goals).norm(dim=-1) < 0.02).all()


@pytest.mark.parametrize("name", SEARCHES)
def test_a_planner_takes_the_shared_arguments_and_repeats_itself_from_the_same_seed(name: str) -> None:
    shared = ["cost_fn", "horizon", "action_low", "action_high", "init", "generators", "num_envs"]
    assert list(inspect.signature(PLANNERS[name]).parameters)[: len(shared)] == shared

    first = PLANNERS[name](quadratic, 3, LOW, HIGH, None, seeded(3), num_envs=3, iterations=3)
    again = PLANNERS[name](quadratic, 3, LOW, HIGH, None, seeded(3), num_envs=3, iterations=3)
    other = PLANNERS[name](quadratic, 3, LOW, HIGH, None, seeded(3, first=1), num_envs=3, iterations=3)
    assert torch.equal(first, again)
    assert not torch.equal(first, other)


@pytest.mark.parametrize("name", list(PLANNERS))
def test_a_plan_does_not_depend_on_the_other_environments(name: str) -> None:
    def second(plans: Tensor) -> Tensor:
        return (plans - TARGETS[1]).square().sum(dim=(-1, -2))

    options = {} if name == "random" else {"iterations": 3}
    together = PLANNERS[name](quadratic, 3, LOW, HIGH, None, seeded(3), num_envs=3, **options)
    alone = PLANNERS[name](second, 3, LOW, HIGH, None, seeded(3)[1:2], num_envs=1, **options)

    assert torch.equal(together[1:2], alone)
    assert not torch.equal(together[1], together[2])


@pytest.mark.parametrize("name", ["cem", "icem", "mppi"])
def test_a_sampling_planner_never_does_worse_than_the_plan_it_starts_from(name: str) -> None:
    init = TARGETS.clamp(-1, 1)

    plan = PLANNERS[name](quadratic, 3, LOW, HIGH, init, seeded(3), samples=8, topk=1, iterations=1)

    # the starting plan is one of the candidates and already the best there is.
    torch.testing.assert_close(plan, init, atol=1e-6, rtol=0)


@pytest.mark.parametrize(("name", "settings"), [("cem", {}), ("icem", {"momentum": 0.0, "keep": 0})])
def test_the_spread_is_refitted_with_a_divisor_of_topk_minus_one(name: str, settings: dict[str, float]) -> None:
    unbounded = torch.full((2,), torch.inf)
    rounds = []

    def record(plans: Tensor) -> Tensor:
        rounds.append(plans)
        return quadratic(plans)

    sizes = {"num_envs": 3, "samples": 4000, "topk": 2, "iterations": 2}
    PLANNERS[name](record, 3, -unbounded, unbounded, None, seeded(3), **sizes, **settings)

    first, second = rounds
    best, _ = common.lowest(first, quadratic(first), topk=2)
    # for two values, the root of their squared deviations over 2 - 1; a divisor of 2 gives 0.71 of it.
    expected = (best[:, 0] - best[:, 1]).abs() / 2**0.5
    torch.testing.assert_close(second.std(dim=1), expected, atol=0, rtol=0.1)


@pytest.mark.parametrize("name", ["cem", "icem", "mppi"])
def test_a_sampling_planner_refuses_a_topk_above_its_samples(name: str) -> None:
    with pytest.raises(ValueError, match="topk is 30, but samples is 16"):
        PLANNERS[name](quadratic, 3, LOW, HIGH, None, seeded(3), num_envs=3, samples=16)


def test_mppi_refuses_a_temperature_of_zero() -> None:
    with pytest.raises(ValueError, match="temperature is 0"):
        PLANNERS["mppi"](quadratic, 3, LOW, HIGH, None, seeded(3), num_envs=3, temperature=0)


def test_icem_refuses_to_keep_as_many_plans_as_it_samples() -> None:
    with pytest.raises(ValueError, match="keep is 8, but samples is 8"):
        icem.plan(quadratic, 3, LOW, HIGH, None, seeded(3), num_envs=3, samples=8, topk=8, keep=8)


def test_the_random_policy_never_calls_the_cost_and_draws_inside_the_range_from_the_seed() -> None:
    def refuse(plans: Tensor) -> Tensor:
        raise AssertionError("the random policy called the cost")

    shared = ["cost_fn", "horizon", "action_low", "action_high", "init", "generators", "num_envs"]
    assert list(inspect.signature(PLANNERS["random"]).parameters)[: len(shared)] == shared
    first = PLANNERS["random"](refuse, 3, LOW, HIGH, None, seeded(3), num_envs=3)
    other = PLANNERS["random"](refuse, 3, LOW, HIGH, None, seeded(3, first=1), num_envs=3)

    assert first.shape == (3, 3, 2) and first.abs().max() <= 1
    assert torch.equal(first, PLANNERS["random"](refuse, 3, LOW, HIGH, None, seeded(3), num_envs=3))
    assert not torch.equal(first, other)


def test_the_random_policy_draws_around_init_with_the_spread_it_is_given() -> None:
    unbounded = torch.full((2,), torch.inf)
    init = torch.tensor([3.0, -2.0]).expand(1, 4000, 2)

    plan = PLANNERS["random"](quadratic, 4000, -unbounded, unbounded, init, seeded(1), std=torch.tensor([0.5, 2.0]))

    torch.testing.assert_close(plan.mean(dim=(0, 1)), torch.tensor([3.0, -2.0]), atol=0.1, rtol=0)
    torch.testing.assert_close(plan.std(dim=(0, 1)), torch.tensor([0.5, 2.0]), atol=0.1, rtol=0)


def test_the_gradient_planner_finds_the_same_plan_whatever_the_units_and_origin_of_the_actions() -> None:
    unbounded = torch.full((2,), torch.inf)
    scale, shift = 10.0, 3.0

    def moved(plans: Tensor) -> Tensor:
        return quadratic((plans - shift) / scale)

    plan = PLANNERS["grad"](quadratic, 3, -unbounded, unbounded, torch.zeros(3, 3, 2), seeded(3), std=1.0)
    other = PLANNERS["grad"](moved, 3, -unbounded, unbounded, torch.full((3, 3, 2), shift), seeded(3), std=scale)
    torch.testing.assert_close(other, plan * scale + shift)


def test_weight_decay_pulls_the_plans_of_the_gradient_planner_toward_the_one_it_starts_from() -> None:
    init, seen = TARGETS.clamp(-1, 1), []

    def flat(plans: Tensor) -> Tensor:
        seen.append(plans.detach() - init[:, None])
        return 0 * plans.sum(dim=(-1, -2))

    PLANNERS["grad"](flat, 3, LOW, HIGH, init, seeded(3), iterations=5, lr=0.1, weight_decay=0.5)

    torch.testing.assert_close(seen[-1], seen[0] * (1 - 0.1 * 0.5) ** 5)


def test_mppi_gives_a_plan_that_costs_the_temperature_more_than_the_best_a_weight_of_1_over_e() -> None:
    seen = []

    def cost(plans: Tensor) -> Tensor:
        seen.append(plans)
        return torch.tensor([[0.0, 0.7]])

    plan = PLANNERS["mppi"](cost, 3, LOW, HIGH, None, seeded(1), samples=2, topk=2, iterations=1, temperature=0.7)

    # the best plan is the starting one, 0.
    torch.testing.assert_close(plan, seen[0][:, 1] / (torch.e + 1))


def test_icem_keeps_its_best_plans_and_at_a_momentum_of_1_draws_the_rest_as_it_did_at_first() -> None:
    unbounded, generators, seen = torch.full((2,), torch.inf), seeded(3), []

    def cost(plans: Tensor) -> Tensor:
        seen.append(plans)
        return (plans - 1).square().sum(dim=(-1, -2))

    settings = {"samples": 16, "topk": 4, "iterations": 2, "std": 0.5, "noise_beta": 1.0, "momentum": 1.0, "keep": 2}
    PLANNERS["icem"](cost, 6, -unbounded, unbounded, None, seeded(3), num_envs=3, **settings)

    first, second = seen
    assert torch.equal(second[:, 1:3], common.lowest(first, cost(first), topk=2)[0])
    _, noise = (icem.colored_noise((16, 2), 6, 1.0, generators, torch.device("cpu")) for _ in range(2))
    torch.testing.assert_close(second[:, 3:], 0.5 * noise.transpose(-1, -2)[:, 3:])


def test_a_plan_starts_from_init_and_the_middle_of_the_range_and_an_unbounded_action_from_zero() -> None:
    low, high = torch.tensor([0.0, -torch.inf]), torch.tensor([4.0, torch.inf])
    init = torch.full((2, 1, 2), 7.0)

    plan = common.initial_plan(3, low, high, init, num_envs=5)
    assert plan.shape == (2, 3, 2)
    assert torch.equal(plan[:, 0], init[:, 0])
    assert torch.equal(plan[:, 1:], torch.tensor([2.0, 0.0]).expand(2, 2, 2))
    assert common.initial_plan(3, low, high, None, num_envs=5).shape == (5, 3, 2)

    assert common.initial_std(low, high, None).tolist() == [2.0, 1.0]
    assert common.initial_std(low, high, 0.5).tolist() == [0.5, 0.5]


def test_lowest_returns_the_cheapest_plans_of_each_environment_best_first() -> None:
    plans = torch.arange(2 * 4 * 1 * 1, dtype=torch.float32).view(2, 4, 1, 1)
    costs = torch.tensor([[3.0, 1.0, 2.0, 0.0], [0.0, 5.0, 4.0, 1.0]])

    best, values = common.lowest(plans, costs, topk=2)

    assert best.flatten(1).tolist() == [[3.0, 1.0], [4.0, 7.0]]
    assert values.tolist() == [[0.0, 1.0], [0.0, 1.0]]


@pytest.mark.parametrize("horizon", [1, 2, 7, 8])
def test_colored_noise_has_unit_variance_and_changes_more_slowly_the_higher_beta_is(horizon: int) -> None:
    white = icem.colored_noise((20_000,), horizon, 0.0, seeded(1), torch.device("cpu"))[0]
    smooth = icem.colored_noise((20_000,), horizon, 2.0, seeded(1), torch.device("cpu"))[0]

    assert white.shape == smooth.shape == (20_000, horizon)
    torch.testing.assert_close(white.var(dim=0), torch.ones(horizon), atol=0.05, rtol=0)
    torch.testing.assert_close(smooth.var(dim=0), torch.ones(horizon), atol=0.05, rtol=0)
    if horizon > 2:
        neighbours = (smooth[:, 1:] * smooth[:, :-1]).mean()
        assert neighbours > 0.3 and (white[:, 1:] * white[:, :-1]).mean().abs() < 0.02
        power = torch.fft.rfft(smooth).abs().square().mean(dim=0)[1:]
        torch.testing.assert_close(power / power[0], torch.arange(1.0, len(power) + 1) ** -2, atol=0, rtol=0.05)
