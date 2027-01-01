"""Tests for the latent analysis."""

import json
import math
import pathlib
import sys
from typing import Any

import pytest
import torch

from jepa_playground import results, run
from jepa_playground.data.episodes import Episodes, EpisodeSubset
from jepa_playground.envs import toy_world
from jepa_playground.eval import __main__ as eval_cli
from jepa_playground.eval import analysis, diagnostics, geometry, latents
from tests.test_world_eval import ExactAngleModel, ExactToyModel, angle_episodes, tiny_run

CPU = torch.device("cpu")


def test_the_probe_recovers_a_linear_map_on_rows_it_was_not_fitted_on() -> None:
    features = torch.randn(200, 6, generator=torch.Generator().manual_seed(0))
    weights, bias = torch.randn(6, 3, generator=torch.Generator().manual_seed(1)), torch.tensor([5.0, -2.0, 100.0])
    targets = features @ weights + bias
    fit = torch.arange(200) < 150

    predicted = analysis.fit_probe(features, targets, fit, ridge=1e-9)
    assert torch.allclose(predicted[~fit], targets[~fit], atol=1e-3)


def test_r_squared_is_one_for_the_truth_zero_for_the_mean_and_nan_for_a_constant() -> None:
    true = torch.tensor([[1.0, 3.0, 7.0], [2.0, 5.0, 7.0], [3.0, 7.0, 7.0]])
    assert torch.allclose(analysis.r_squared(true, true)[:2], torch.ones(2, dtype=torch.float64))
    mean = true.mean(dim=0).expand(3, -1)
    assert torch.allclose(analysis.r_squared(mean, true)[:2], torch.zeros(2, dtype=torch.float64))
    assert analysis.r_squared(true, true)[2].isnan()


def test_points_along_one_direction_have_one_component_and_sit_at_their_distance_along_it() -> None:
    along = torch.linspace(-1, 1, 21)
    direction = torch.tensor([1.0, 1.0, 0.0, 0.0]) / 2**0.5
    projected, shares = diagnostics.principal_components(along[:, None] * direction, 3)

    assert shares.shape == (4,) and shares[0] == pytest.approx(1.0) and shares.sum() == pytest.approx(1.0)
    assert torch.allclose(projected[:, 0].abs(), along.abs(), atol=1e-6)
    assert torch.allclose(projected[:, 1:], torch.zeros(21, 2), atol=1e-6)


def test_fewer_dimensions_than_components_are_padded_with_zeros() -> None:
    projected, shares = diagnostics.principal_components(torch.randn(10, 2), 3)
    assert projected.shape == (10, 3) and shares.shape == (2,) and (projected[:, 2] == 0).all()


def columns(state: torch.Tensor) -> dict[str, torch.Tensor]:
    """10 episodes of 20 frames, latents equal to the state, last 4 episodes marked test."""

    episode = torch.arange(10).repeat_interleave(20)
    return {
        "latents": state.clone(),
        "state": state,
        "episode": episode,
        "step": torch.arange(20).repeat(10),
        "test": episode >= 6,
    }


def test_a_latent_that_is_the_state_scores_one_and_the_kept_frames_are_test_frames_in_order() -> None:
    state = torch.rand(200, 2, generator=torch.Generator().manual_seed(0))
    found = analysis.analyse(columns(state), "state", ("x", "y"), ridge=1e-6, frames=40, stride=1, goal_offset=5)

    assert found["names"] == ["x", "y"] and found["r2"]["x"] == pytest.approx(1.0)
    assert found["metrics"]["r2"] == pytest.approx(1.0) and found["metrics"]["top3_variance"] == pytest.approx(1.0)
    kept = found["frames"]
    assert kept["episode"][:11] == [6] * 10 + [7] and kept["step"][:3] == [0, 2, 4]
    assert len(kept["state"]) == len(kept["predicted"]) == len(kept["components"]) == 40
    assert len(kept["components"][0]) == 3 and len(found["variance"]) == 2
    assert found["metrics"]["distance_alignment"] > 0.99
    assert {"straightness", "smoothness"} <= found["metrics"].keys()
    # expect no action metrics, as the columns have no action.
    assert not {"linear_dynamics_r2", "inverse_dynamics_r2"} & found["metrics"].keys()


def test_an_angle_the_latent_holds_in_full_scores_one() -> None:
    # an angle over three turns, as an environment that counts whole turns records it.
    state = torch.rand(200, 2, generator=torch.Generator().manual_seed(0)) * torch.tensor([1.0, 6 * math.pi])
    made = columns(state)
    made["latents"] = torch.stack([state[:, 0], state[:, 1].sin(), state[:, 1].cos()], dim=1)
    found = analysis.analyse(made, "state", ("x", "angle"), 1e-6, 40, 1, 5, angles=("angle",))

    assert found["names"] == ["x", "angle"]
    assert found["r2"] == {"x": pytest.approx(1.0), "angle": pytest.approx(1.0)}
    assert found["metrics"]["r2_angle"] == found["metrics"]["r2"] == pytest.approx(1.0)
    # both angles are shown within one turn.
    assert found["frames"]["predicted"] == [pytest.approx(row, abs=0.01) for row in found["frames"]["state"]]
    assert all(0 <= angle <= 2 * math.pi for _, angle in found["frames"]["state"])


def test_the_angle_shown_for_a_latent_that_holds_nothing_does_not_follow_the_true_one() -> None:
    made = columns(2 * math.pi * torch.rand(200, 1, generator=torch.Generator().manual_seed(0)))
    made["latents"] = torch.randn(200, 4, generator=torch.Generator().manual_seed(1))
    frames = analysis.analyse(made, "state", ("angle",), 1.0, 1000, 1, 5, angles=("angle",))["frames"]

    shown = torch.tensor([frames["state"], frames["predicted"]]).squeeze(2)
    assert abs(torch.corrcoef(shown)[0, 1]) < 0.3


def test_the_geometry_of_the_latents_is_that_of_the_test_frames_alone() -> None:
    made = columns(torch.rand(200, 2, generator=torch.Generator().manual_seed(0)))
    made["latents"] = torch.randn(200, 2, generator=torch.Generator().manual_seed(1))
    made["latents"][~made["test"]] *= torch.tensor([100.0, 1.0])
    found = analysis.analyse(made, "state", ("x", "y"), ridge=1.0, frames=40, stride=1, goal_offset=5)["metrics"]

    assert found["gaussian_distance"] < 0.05 and found["isotropy"] > 0.9


def test_collapsed_latents_are_far_from_a_standard_normal_and_have_no_isotropy_to_report() -> None:
    made = columns(torch.rand(200, 2, generator=torch.Generator().manual_seed(0)))
    made["latents"] = torch.zeros(200, 2)
    found = analysis.analyse(made, "state", ("x", "y"), ridge=1.0, frames=40, stride=1, goal_offset=5)["metrics"]

    assert found["gaussian_distance"] == pytest.approx(0.402, abs=1e-3)
    assert "isotropy" not in found


def test_each_named_factor_is_matched_to_the_latent_that_follows_it_on_the_test_frames() -> None:
    state = torch.rand(200, 3, generator=torch.Generator().manual_seed(0)) * torch.tensor([1.0, 1.0, 2 * math.pi])
    made = columns(state)
    # the angle, then y with its sign flipped; no latent follows the speed, which is not a factor.
    made["latents"] = torch.stack([(state[:, 2] - 1).cos(), -state[:, 0]], dim=1)
    names = ("y", "speed", "angle")
    found = analysis.analyse(made, "state", names, 1.0, 40, 1, 5, factor_names=("y", "angle"), angles=("angle",))

    assert found["matched"] == {
        "y": {"latent": 1, "pearson": pytest.approx(1.0)},
        "angle": {"latent": 0, "pearson": pytest.approx(1.0)},
    }
    assert found["metrics"]["matched_pearson"] == pytest.approx(1.0)
    scores = geometry.neighbourhoods(made["latents"], state[:, [0, 2]], [False, True], made["episode"])
    assert (found["metrics"]["trustworthiness"], found["metrics"]["continuity"]) == scores


@pytest.mark.parametrize("held_out", [False, True])
def test_a_factor_that_does_not_vary_on_one_side_is_named_and_left_out(
    held_out: bool, caplog: pytest.LogCaptureFixture
) -> None:
    made = columns(torch.rand(200, 2, generator=torch.Generator().manual_seed(0)))
    made["state"][made["test"] == held_out, 1] = 0.3
    found = analysis.analyse(made, "state", ("x", "y"), 1.0, 40, 1, 5, factor_names=("x", "y"))

    assert found["matched"].keys() == {"x"} and found["metrics"]["matched_pearson"] == pytest.approx(1.0)
    assert "leaving out factors y:" in caplog.text


def test_names_that_do_not_fit_the_state_are_replaced_and_a_constant_entry_has_no_score() -> None:
    state = torch.cat([torch.rand(200, 1), torch.full((200, 1), 3.0)], dim=1)
    found = analysis.analyse(columns(state), "state", ("a", "b", "c"), 1.0, 1000, 1, 5, factor_names=("a",))
    assert found["names"] == ["state_0", "state_1"] and found["r2"]["state_1"] is None
    assert "r2_state_1" not in found["metrics"]
    # which entry the factor was is unknown.
    assert found["matched"] == {}
    assert not {"matched_pearson", "trustworthiness", "continuity"} & found["metrics"].keys()


def test_a_state_that_never_varies_is_refused() -> None:
    with pytest.raises(ValueError, match="is constant"):
        analysis.analyse(
            columns(torch.ones(200, 2)), "state", ("x", "y"), ridge=1.0, frames=10, stride=1, goal_offset=5
        )


def probe_by_horizon(model: ExactToyModel, horizons: tuple[int, ...], long: int = 10) -> dict[int, tuple[float, float]]:
    """Fits on 30 toy episodes of 40 frames and rolls out from the other 10, of which only `long` keep every frame."""

    made = toy_world.episodes(40, 40, seed=1)
    # cut the other test episodes too short to hold a window.
    made[30 + long :] = [{key: column[:5] for key, column in episode.items()} for episode in made[30 + long :]]
    columns = latents.extract_latents(model, Episodes.from_episodes(made, 1), CPU)
    columns["test"] = columns["episode"] >= 30
    windows = EpisodeSubset(Episodes.from_episodes(made, max(horizons) + 1), torch.arange(30, 40))
    return analysis.probe_by_horizon(model, windows, columns, "state", ("x", "y"), (), horizons, 1e-6, 500, 0, CPU)


def test_the_state_probe_reads_the_state_from_every_rollout_of_an_exact_model() -> None:
    scores = probe_by_horizon(ExactToyModel(), (1, 16, 32))
    assert scores.keys() == {1, 16, 32}
    assert all(score > 0.99 and abs(drop) < 0.01 for score, drop in scores.values())


def test_the_state_probe_reads_an_angle_from_every_rollout_of_an_exact_model(monkeypatch: pytest.MonkeyPatch) -> None:
    made = angle_episodes(40, 40, monkeypatch)
    columns = latents.extract_latents(ExactAngleModel(), Episodes.from_episodes(made, 1), CPU)
    columns["test"] = columns["episode"] >= 30
    windows = EpisodeSubset(Episodes.from_episodes(made, 33), torch.arange(30, 40))
    scores = analysis.probe_by_horizon(
        ExactAngleModel(), windows, columns, "state", ("angle",), ("angle",), (1, 32), 1e-6, 500, 0, CPU
    )
    assert all(score > 0.99 and abs(drop) < 0.01 for score, drop in scores.values())


def test_the_state_probe_reads_less_the_further_a_model_blind_to_actions_rolls_out() -> None:
    blind = probe_by_horizon(ExactToyModel(moves=False), (1, 16, 32))
    exact = probe_by_horizon(ExactToyModel(), (1, 16, 32))
    assert blind[1][0] > blind[16][0] > blind[32][0] and blind[32][0] < exact[32][0]
    # the true latents of the same frames still give the state, so the drop is all of what the rollout lost.
    assert blind[1][1] < blind[16][1] < blind[32][1]
    assert all(score + drop > 0.99 for score, drop in blind.values())


def test_a_horizon_is_scored_against_the_spread_of_the_whole_test_set() -> None:
    # read the first frame's state for every horizon, as a model blind to actions does, on one episode's windows.
    made = toy_world.episodes(40, 40, seed=1)
    state = torch.stack([made[30]["state"][start : start + 33] for start in range(8)]).double()  # [8, 33, 2]
    spread = torch.cat([episode["state"] for episode in made[30:31]] + [e["state"][:5] for e in made[31:]])
    expected = 1 - (state[:, 0] - state[:, 32]).square().mean(dim=0) / spread.double().var(dim=0, correction=0)
    found = probe_by_horizon(ExactToyModel(moves=False), (32,), long=1)[32][0]
    assert found == pytest.approx(float(expected.mean()), abs=0.01)


def test_the_probe_warns_when_few_test_episodes_are_long_enough(caplog: pytest.LogCaptureFixture) -> None:
    probe_by_horizon(ExactToyModel(), (1, 16), long=5)
    assert "scored on windows" not in caplog.text
    probe_by_horizon(ExactToyModel(), (1, 16), long=4)
    assert "scored on windows from 4 of 10 test episodes" in caplog.text


def surprise(model: ExactToyModel, count: int = 500) -> float:
    """Scores the model on windows of 2 steps from 10 toy episodes of 40 frames."""

    windows = Episodes.from_episodes(toy_world.episodes(10, 40, seed=1), 2)
    return analysis.surprise(model, windows, count, 0, CPU)


def test_an_exact_model_is_almost_always_more_surprised_by_a_wrong_action() -> None:
    # expect a little short of 1, as a wall can give a wrong action the true outcome and the disc is drawn in whole
    # pixels, so the encoder cannot order outcomes closer than a fraction of a pixel.
    assert surprise(ExactToyModel()) > 0.99


def test_a_model_blind_to_actions_cannot_tell_a_wrong_action_from_the_true_one() -> None:
    assert surprise(ExactToyModel(moves=False)) == 0.5


def test_surprise_needs_two_windows() -> None:
    assert math.isnan(surprise(ExactToyModel(), count=1))


def test_the_eval_command_writes_the_analysis_and_a_result(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    path = tiny_run(tmp_path / "data")  # the run lands in tmp_path / "runs"
    task = "analysis episodes=3 test_fraction=0.34 frames=10 horizons=1,1000"
    monkeypatch.setattr(sys, "argv", ["eval", str(path), *task.split(), "--device", "cpu"])
    opened, load_trained = [], run.load_trained

    def counted(run_dir: pathlib.Path, *args: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        opened.append(run_dir)
        return load_trained(run_dir, *args)

    monkeypatch.setattr(run, "load_trained", counted)
    eval_cli.main()

    assert opened == [path]  # the checkpoint is read once and handed on
    written = json.loads((path / analysis.FILE).read_text())
    assert written["env"] == "toy" and written["names"] == ["x", "y"]
    assert 0 < len(written["frames"]["episode"]) <= 10
    assert written["settings"]["stride"] == 1  # read from the toy world model's action_block
    assert {"distance_alignment", "linear_dynamics_r2", "smoothness"} <= written["metrics"].keys()
    pearsons = [pair["pearson"] for pair in written["matched"].values()]
    assert written["matched"].keys() == {"x", "y"}  # the factors of the toy environment
    assert written["metrics"]["matched_pearson"] == pytest.approx(sum(pearsons) / 2)
    # no held-out toy episode is long enough to roll out 1000 steps.
    assert {"rollout_r2_h1", "rollout_r2_drop_h1"} <= set(written["metrics"])
    assert "rollout_r2_h1000" not in written["metrics"]
    assert "leaving out horizons 1000" in caplog.text
    assert 0 <= written["metrics"]["surprise_auc"] <= 1
    assert {row["kind"] for row in results.aggregate(results.load_results([path]))} == {"analysis"}
    result = json.loads((path / "result-analysis.json").read_text())
    assert result["data"]["stride"] == 1 and result["metrics"] == written["metrics"]


def test_the_eval_command_refuses_an_unknown_environment(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tiny_run(tmp_path / "data")  # the run lands in tmp_path / "runs"
    monkeypatch.setattr(sys, "argv", ["eval", str(path), "analysis", "env=moon", "--device", "cpu"])
    with pytest.raises(SystemExit):
        eval_cli.main()
    assert "give env= one of" in capsys.readouterr().err
