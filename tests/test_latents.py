"""Latents of held-out frames: each row beside its own state, episode and step, and the cache in a run directory."""

import pathlib
import sys

import pytest
import torch

from jepa_playground.data.episodes import Episodes
from jepa_playground.envs import toy_env
from jepa_playground.eval import latents
from tests.test_world_eval import ExactToyModel, tiny_run

CPU = torch.device("cpu")


def frames(num_episodes: int = 6, num_frames: int = 9) -> Episodes:
    return Episodes.from_episodes(toy_env.episodes(num_episodes, num_frames, seed=1), 1)


def test_each_latent_sits_beside_the_state_episode_and_step_of_its_own_frame() -> None:
    columns = latents.extract_latents(ExactToyModel(), frames(), CPU)
    episodes = toy_env.episodes(6, 9, seed=1)

    # the exact model's latent is the disc's position, which is the toy world's state.
    assert torch.allclose(columns["latents"], columns["state"], atol=0.02)
    assert torch.equal(columns["state"], torch.cat([episode["state"] for episode in episodes]))
    assert columns["episode"].tolist() == [e for e in range(6) for _ in range(9)]
    assert columns["step"].tolist() == list(range(9)) * 6
    assert columns["action"].shape == (54, 2) and columns["action"][8].isnan().all()
    assert "pixels" not in columns


def test_a_latent_with_tokens_is_averaged_over_them() -> None:
    class Tokens(ExactToyModel):
        def encode(self, frames: torch.Tensor) -> torch.Tensor:
            position = super().encode(frames)  # [B, T, 2]
            return torch.stack([position - 1, position, position + 1], dim=2)  # [B, T, 3, 2]

    columns = latents.extract_latents(Tokens(), frames(), CPU)
    assert columns["latents"].shape == (54, 2)
    assert torch.allclose(columns["latents"], columns["state"], atol=0.02)


def test_windows_of_more_than_one_step_are_refused() -> None:
    windows = Episodes.from_episodes(toy_env.episodes(2, 9, seed=1), 3)
    with pytest.raises(ValueError, match="hold 3 steps"):
        latents.extract_latents(ExactToyModel(), windows, CPU)


def test_the_chosen_episodes_are_whole_and_the_same_for_a_seed() -> None:
    chosen = latents.choose_episodes(frames(), 4, seed=0)
    assert len(chosen.episodes) == 4 and len(chosen) == 4 * 9
    assert torch.equal(chosen.episodes, latents.choose_episodes(frames(), 4, seed=0).episodes)
    assert not torch.equal(chosen.episodes, latents.choose_episodes(frames(), 4, seed=1).episodes)
    assert len(latents.choose_episodes(frames(), 100, seed=0).episodes) == 6


def test_a_run_caches_its_latents_with_no_episode_on_both_sides_of_the_test_mark(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tiny_run(tmp_path / "data")  # the run lands in tmp_path / "runs"
    settings = {"episodes": 5, "test_fraction": 0.4, "seed": 0}
    columns = latents.run_latents(path, settings, CPU)

    test_episodes = set(columns["episode"][columns["test"]].tolist())
    fit_episodes = set(columns["episode"][~columns["test"]].tolist())
    assert (len(test_episodes), len(fit_episodes)) == (2, 3) and not test_episodes & fit_episodes
    assert columns["latents"].ndim == 2 and len(columns["latents"]) == len(columns["state"]) == len(columns["test"])

    def fail(*_: object) -> None:
        raise AssertionError("the cache was not used")

    with monkeypatch.context() as patch:
        patch.setattr(latents, "extract_latents", fail)
        again = latents.run_latents(path, settings, CPU)
        assert torch.equal(again["latents"], columns["latents"])
        # other settings are other frames, so the cache does not answer for them.
        with pytest.raises(AssertionError, match="cache was not used"):
            latents.run_latents(path, {**settings, "episodes": 4}, CPU)


def test_the_command_writes_the_cache_then_reads_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tiny_run(tmp_path / "data")  # the run lands in tmp_path / "runs"
    monkeypatch.setattr(sys, "argv", ["latents", str(path), "episodes=3", "test_fraction=0.34", "--device", "cpu"])
    latents.main()
    first = capsys.readouterr().out
    latents.main()
    assert first.startswith(f"wrote {path / 'latents.pt'}: latents [")
    assert "from 3 episodes (1 marked for testing)" in first
    assert capsys.readouterr().out.startswith("read cached")


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["frames=3"], "Unknown config key frames. Keys at the top level: episodes, seed, test_fraction."),
        (["test_fraction=1.0"], "test_fraction 1.0 of 2 episodes holds 2 out of training."),
    ],
)
def test_the_command_refuses_a_bad_setting_in_one_line(
    arguments: list[str],
    message: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tiny_run(tmp_path / "data")  # the run lands in tmp_path / "runs"
    monkeypatch.setattr(sys, "argv", ["latents", str(path), "episodes=2", *arguments, "--device", "cpu"])
    with pytest.raises(SystemExit):
        latents.main()
    assert capsys.readouterr().err.splitlines()[-1] == f"latents: error: {message}"


def test_a_run_that_is_not_a_world_model_is_refused(run_dir: pathlib.Path) -> None:
    with pytest.raises(ValueError, match="is not a world model"):
        latents.run_latents(run_dir, device=CPU)
