"""LeWM: what its loss and rollout compute, and a tiny run trained and evaluated through the commands."""

import dataclasses
import functools
import json
import math
import pathlib
import shutil
import sys

import lance
import pyarrow
import pytest
import torch

from jepa_playground import import_weights, results, run, training, variants
from jepa_playground.config import load_config
from jepa_playground.data import normalised
from jepa_playground.data.episodes import Episodes, append_episodes, load_episodes
from jepa_playground.eval import __main__ as eval_cli
from jepa_playground.eval import visualize, world
from jepa_playground.variants.lewm import train as lewm_train
from jepa_playground.variants.lewm.model import from_official
from jepa_playground.viewer import server
from jepa_playground.world_model import WorldModel
from tests.conftest import VARIANTS, assert_each_action_matters, randomise, run_cli, shipped_config
from tests.test_bench import tiny_config
from tests.test_resume import lewm_overrides
from tests.test_train_smoke import LEWM_CONFIG, run_main, run_records

CPU = torch.device("cpu")


def build(tmp_path: pathlib.Path) -> tuple[lewm_train.LeWM, torch.Tensor, torch.Tensor]:
    """A tiny model in evaluation mode that reads its actions, with one batch of training windows."""

    torch.manual_seed(0)
    model, _, loader = lewm_train.build(tiny_config("lewm", tmp_path), CPU)
    randomise(model.predictor)
    batch = next(iter(loader))
    return model.eval(), batch.inputs, batch.conditioning


@pytest.mark.parametrize("steps", [3, 6])
def test_the_loss_refuses_windows_that_are_not_one_step_longer_than_the_history(
    steps: int, tmp_path: pathlib.Path
) -> None:
    model, frames, actions = build(tmp_path)
    frames, actions = (torch.cat([data, data], dim=1)[:, :steps] for data in (frames, actions))

    with pytest.raises(ValueError, match=f"{steps} steps"):
        model(frames, actions)


def test_the_loss_is_the_error_of_each_next_latent_plus_the_weighted_penalty(tmp_path: pathlib.Path) -> None:
    model, frames, actions = build(tmp_path)
    latents = model.encode(frames)
    assert_each_action_matters(lambda taken: model.predict(latents[:, :3], taken), actions)

    terms = model(frames, actions, step=3)

    predicted = model.predict(latents[:, :3], actions)
    torch.testing.assert_close(terms["prediction_loss"], (predicted - latents[:, 1:]).square().mean())
    expected = terms["prediction_loss"] + model.regularizer_weight * terms["regularizer_loss"]
    torch.testing.assert_close(terms["loss"], expected)
    assert latents.shape == (len(frames), 4, 16)


def test_the_data_statistics_are_stored_and_a_missing_action_counts_as_the_mean_one(tmp_path: pathlib.Path) -> None:
    model, frames, _ = build(tmp_path)
    assert model.action_std.shape == (10,) and not torch.equal(model.action_std, torch.ones(10))

    latents, mean_action = model.encode(frames[:1, :1]), model.action_mean.expand(1, 1, -1)
    missing = model.predict(latents, torch.full((1, 1, 10), torch.nan))
    torch.testing.assert_close(missing, model.predict(latents, mean_action))
    assert not torch.allclose(missing, model.predict(latents, mean_action + model.action_std))
    assert "action_mean" in model.state_dict()


def test_lewm_is_a_world_model_whose_rollout_feeds_each_prediction_back_in(tmp_path: pathlib.Path) -> None:
    model, frames, _ = build(tmp_path)
    assert isinstance(model, WorldModel)
    latents = model.encode(frames[:2, :1])
    actions = torch.randn(2, 3, 5, 10)
    assert_each_action_matters(lambda taken: model.rollout(latents, taken), actions)

    predicted = model.rollout(latents, actions)
    assert predicted.shape == (2, 3, 5, 16)

    # by hand for one candidate: the predictor sees at most the last three latents and their actions.
    imagined = latents[1:, :1]
    for h in range(5):
        first = max(0, h - 2)
        step = model.predict(imagined[:, first:], actions[1:, 2, first : h + 1])[:, -1:]
        imagined = torch.cat([imagined, step], dim=1)
    torch.testing.assert_close(predicted[1, 2], imagined[0, 1:], atol=1e-5, rtol=0)

    goal = model.encode(frames[:2, -1:])[:, 0]
    torch.testing.assert_close(
        model.cost(predicted, goal)[1, 2], (imagined[0, -1] - goal[1]).square().sum(), rtol=1e-4, atol=0
    )


def train_tiny_run(tmp_path: pathlib.Path, *overrides: str) -> pathlib.Path:
    """Trains a tiny run for two epochs on fake episodes through the train command and returns its directory."""

    with pytest.MonkeyPatch.context() as monkeypatch:
        run_main(monkeypatch, training.main, LEWM_CONFIG, [*lewm_overrides(tmp_path), *overrides])
    return tmp_path / "runs" / "lewm_pusht"


@pytest.fixture(scope="module")
def lewm_run(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    return train_tiny_run(tmp_path_factory.mktemp("lewm"))


@pytest.fixture
def lewm_run_dir(lewm_run: pathlib.Path, tmp_path: pathlib.Path) -> pathlib.Path:
    """A copy of the LeWM run that a test may change."""

    return shutil.copytree(lewm_run, tmp_path / lewm_run.name)


def test_training_logs_finite_losses_and_saves_a_checkpoint(lewm_run: pathlib.Path) -> None:
    records, collapse = run_records({"variant": "lewm", "run": {"dir": str(lewm_run.parent), "name": lewm_run.name}})
    assert len(records) > 2 and collapse
    assert all(torch.isfinite(torch.tensor(record["loss"])) for record in records)
    assert {"prediction_loss", "regularizer_loss"} <= set(records[0])
    assert torch.load(lewm_run / "ckpt.pt")["epoch"] == 1


def test_lewm_trains_on_a_lance_dataset_read_by_loader_workers(tmp_path: pathlib.Path) -> None:
    generator = torch.Generator().manual_seed(0)
    made = [
        {
            "pixels": torch.randint(0, 256, (30, 28, 28, 3), dtype=torch.uint8, generator=generator),
            "action": torch.randn(30, 2, generator=generator),
        }
        for _ in range(4)
    ]
    path = tmp_path / "pusht.lance"
    append_episodes(path, made)

    run_dir = train_tiny_run(
        tmp_path, "data.fake_data=false", f"data.path={path}", "data.num_workers=1", "optimization.max_steps=2"
    )
    records, _ = run_records({"variant": "lewm", "run": {"dir": str(run_dir.parent), "name": run_dir.name}})
    losses = [record["loss"] for record in records]
    assert len(losses) == 2 and all(math.isfinite(loss) for loss in losses)


def test_episodes_of_another_image_size_are_refused_naming_the_settings_to_change(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    episode = {"pixels": torch.zeros(30, 64, 64, 3, dtype=torch.uint8), "action": torch.randn(30, 2)}
    append_episodes(tmp_path / "toy.lance", [episode] * 4)

    with pytest.raises(SystemExit):
        train_tiny_run(tmp_path, "data.fake_data=false", f"data.path={tmp_path / 'toy.lance'}")

    error = capsys.readouterr().err.splitlines()[-1]
    assert "(64, 64)" in error and "model.image_size" in error and "model.patch_size" in error


@pytest.mark.parametrize("path", sorted((VARIANTS / "lewm" / "configs").glob("*.yaml")), ids=lambda path: path.stem)
def test_fake_data_gives_the_diagnostics_as_much_as_a_shipped_run_and_trains_on_the_same_windows(
    path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = load_config(str(path), ["data.fake_data=true", "model.image_size=4"])
    steps, frameskip = config["views"]["num_frames"], config["data"]["frameskip"]

    frames, _ = lewm_train.held_out_frames(config, 384)
    windows = world.logged_windows(
        functools.partial(lewm_train.diagnosed_episodes, config), steps, lewm_train.ACTION_WINDOWS
    )

    assert len(frames) == 384 and windows is not None and windows["pixels"].shape[:2] == (lewm_train.ACTION_WINDOWS, 6)
    assert not caplog.messages
    episodes = lewm_train.all_episodes(config, steps, frameskip, None)
    training_windows, held_out = lewm_train.split(config, episodes)
    alone, _ = lewm_train.split({**config, "data": {**config["data"], "fake_data": False}}, episodes)
    assert training_windows.indices == alone.indices and len(training_windows.episodes) == 5
    assert len(training_windows) >= config["data"]["batch_size"]
    trained_on = episodes.columns["pixels"].flatten(1)
    assert not (held_out[0]["pixels"].flatten(1)[:, None] == trained_on).all(dim=-1).any()


def sides(count: int, *overrides: str) -> tuple[list[int], list[int]]:
    """The episodes a run trains on and those it holds out, of a dataset of count episodes."""

    episodes = Episodes.from_episodes([{"action": torch.zeros(2, 2)} for _ in range(count)], 1, 1)
    training_windows, held_out = lewm_train.split(shipped_config(LEWM_CONFIG, [*overrides]), episodes)
    return training_windows.episodes.tolist(), held_out.episodes.tolist()


def test_every_run_seed_holds_out_the_same_episodes() -> None:
    assert sides(40, "run.seed=0") == sides(40, "run.seed=1")


def test_another_split_seed_holds_out_other_episodes() -> None:
    assert sides(40, "data.split_seed=0") != sides(40, "data.split_seed=1")


@pytest.mark.parametrize("more", [41, 400])
def test_an_episode_stays_on_its_side_when_episodes_are_added(more: int) -> None:
    trained_on, held_out = sides(40)
    trained_on_later, held_out_later = sides(more)

    assert [episode for episode in held_out_later if episode < 40] == held_out
    assert [episode for episode in trained_on_later if episode < 40] == trained_on


def test_an_episode_stays_on_its_side_when_another_is_deleted_from_the_file(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "episodes.lance"
    # an episode's actions are its number, so a window shows where it came from.
    append_episodes(path, [{"action": torch.full((2, 2), float(episode))} for episode in range(40)])
    lance.dataset(path).delete("episode_idx = 3")

    split = lewm_train.split(shipped_config(LEWM_CONFIG, []), load_episodes(path, num_steps=1))
    trained_on, held_out = ({int(side[index]["action"][0, 0]) for index in range(len(side))} for side in split)
    assert held_out == {1, 7, 11, 15, 22, 39}
    assert trained_on == set(range(40)) - held_out - {3}


def test_a_file_that_numbers_its_episodes_with_unsigned_integers_is_split_the_same(tmp_path: pathlib.Path) -> None:
    append_episodes(tmp_path / "signed.lance", [{"action": torch.zeros(2, 2)} for _ in range(40)])
    rows = lance.dataset(tmp_path / "signed.lance").to_table()
    ids = rows["episode_idx"].cast(pyarrow.uint32())
    lance.write_dataset(rows.drop_columns("episode_idx").append_column("episode_idx", ids), tmp_path / "unsigned.lance")

    _, held_out = lewm_train.split(shipped_config(LEWM_CONFIG, []), load_episodes(tmp_path / "unsigned.lance", 1))
    assert held_out.episodes.tolist() == [1, 7, 11, 15, 22, 39]


def test_about_the_share_asked_for_is_held_out_of_many_episodes() -> None:
    trained_on, held_out = sides(2000, "data.test_fraction=0.25")
    assert 400 < len(held_out) < 600 and sorted(trained_on + held_out) == list(range(2000))


def test_no_episode_is_held_out_at_a_share_of_zero() -> None:
    assert sides(40, "data.test_fraction=0") == (list(range(40)), [])


@pytest.mark.parametrize(("test_fraction", "count"), [(0.001, 0), (0.999, 40)])
def test_a_split_that_leaves_one_side_without_episodes_is_refused(test_fraction: float, count: int) -> None:
    with pytest.raises(ValueError, match=f"split_seed=0 holds out {count} of 40 episodes"):
        sides(40, f"data.test_fraction={test_fraction}")


def test_fake_data_is_held_out_though_the_split_seed_holds_out_none_of_its_episodes() -> None:
    config = shipped_config(LEWM_CONFIG, ["data.fake_data=true", "model.image_size=4", "data.split_seed=2"])
    training_windows, held_out = lewm_train.split(config, lewm_train.all_episodes(config, 1, 1, None))
    assert len(training_windows.episodes) == 6 and len(held_out) > 0


def test_the_patches_drawn_of_an_encoder_without_a_class_token_are_all_of_them(tmp_path: pathlib.Path) -> None:
    overrides = [each for each in lewm_overrides(tmp_path) if not each.startswith("model.projector_")]
    settings = ["model.pool=mean", "model.projector=none", "logging.media_every=1", "optimization.max_steps=1"]

    with pytest.MonkeyPatch.context() as monkeypatch:
        run_main(monkeypatch, training.main, LEWM_CONFIG, [*overrides, *settings])

    media = tmp_path / "runs/lewm_pusht/media"
    assert {path.name for path in media.iterdir()} >= {"patch_features", "spectrum"}


def test_the_patches_drawn_leave_out_the_class_token(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    drawn: list[tuple[torch.Tensor, torch.Tensor]] = []
    monkeypatch.setattr(visualize, "log_patch_features", lambda path, step, *images: drawn.append(images))
    settings = ["logging.media_every=1", "optimization.max_steps=1", "optimization.lr=0"]

    model = lewm_train.train(shipped_config(LEWM_CONFIG, [*lewm_overrides(tmp_path), *settings]))

    [(pictures, patches)] = drawn
    with torch.no_grad():
        tokens = model.encoder(normalised((pictures * 255).round().byte()))
    assert tokens.size(1) == patches.size(1) + 1
    torch.testing.assert_close(patches[: len(tokens)], tokens[:, 1:])


def test_the_shipped_schedule_moves_the_learning_rate_every_step_as_the_official_code_does(
    lewm_run: pathlib.Path,
) -> None:
    records, _ = run_records({"variant": "lewm", "run": {"dir": str(lewm_run.parent), "name": lewm_run.name}})
    last_epoch = [record["lr"] for record in records if record["epoch"] == 1]

    assert len(last_epoch) > 1 and len(set(last_epoch)) == len(last_epoch)


def test_the_eval_command_scores_rollouts_and_the_state_probe_of_a_lewm_run(
    lewm_run_dir: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for task in ("rollout windows=4", "state_probe env=pusht"):
        monkeypatch.setattr(sys, "argv", ["eval", str(lewm_run_dir), *task.split(), "--device", "cpu"])
        eval_cli.main()

    kinds = {row["kind"]: row for row in results.aggregate(results.load_results([lewm_run_dir]))}
    assert set(kinds) == {"rollout", "state_probe"}


def test_a_run_without_a_regulariser_ends_further_from_a_standard_normal_than_one_with_sigreg(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    longer = ["data.batch_size=16", "optimization.epochs=15", "optimization.lr=1e-3"]
    distance = {}
    for regularizer in ("sigreg", "none"):
        path = train_tiny_run(tmp_path / regularizer, *longer, f"loss.regularizer={regularizer}")
        task = "analysis env=pusht test_fraction=0.5 horizons=1"
        monkeypatch.setattr(sys, "argv", ["eval", str(path), *task.split(), "--device", "cpu"])
        eval_cli.main()
        distance[regularizer] = json.loads((path / "analysis.json").read_text())["metrics"]["gaussian_distance"]

    assert distance["sigreg"] < distance["none"] - 0.05


def test_a_lewm_run_names_its_environment_only_when_its_file_name_names_exactly_one(
    lewm_run_dir: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert lewm_train.env({"data": {"path": "data/pusht_expert_train.lance"}}) == "pusht"
    assert lewm_train.env({"data": {"path": "data/tworoom.lance"}}) == "tworoom"
    assert lewm_train.env(shipped_config("lewm/configs/reacher_LeWM.yaml", [])) == "reacher"
    assert lewm_train.env(shipped_config("lewm/configs/cube_LeWM.yaml", [])) == "cube"
    assert lewm_train.env(shipped_config("lewm/configs/scene_LeWM.yaml", [])) == "scene"
    assert lewm_train.env({"data": {"path": "pusht/episodes.lance"}}) is None
    assert lewm_train.env({"data": {"path": "pusht_then_tworoom.lance"}}) is None
    assert lewm_train.env({"data": {"path": "data/pusht_expert_train.lance", "fake_data": True}}) is None

    # the test run trained on fake data, so a task that needs the environment asks for it.
    monkeypatch.setattr(sys, "argv", ["eval", str(lewm_run_dir), "state_probe", "--device", "cpu"])
    with pytest.raises(SystemExit):
        eval_cli.main()
    assert (
        "does not name its environment; give env= one of: cube, pusht, reacher, scene, toy, tworoom."
        in capsys.readouterr().err
    )


def as_published(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Renames a model's weights to the names of a checkpoint published by the LeWM authors."""

    blocks = {"attention.project": "attention.output.dense", "mlp.0": "intermediate.dense", "mlp.2": "output.dense"}
    blocks |= {"norm1": "layernorm_before", "norm2": "layernorm_after"}
    actions = {"0": "patch_embed", "1": "embed.0", "3": "embed.2"}
    first_position = torch.randn(1, 1, state["encoder.class_token"].size(-1))
    published = {
        "encoder.embeddings.cls_token": state["encoder.class_token"] - first_position,
        "encoder.embeddings.position_embeddings": torch.cat([first_position, state["encoder.position_embedding"]], 1),
    }
    for key, value in state.items():
        # the action statistics have no dot in their names, and a published checkpoint does not hold them.
        if "." not in key or key in ("encoder.class_token", "encoder.position_embedding"):
            continue
        stem, kind = key.rsplit(".", 1)
        if stem.endswith("attention.qkv"):
            layer = stem.split(".")[2]
            for name, third in zip(("query", "key", "value"), value.chunk(3), strict=True):
                published[f"encoder.encoder.layer.{layer}.attention.attention.{name}.{kind}"] = third
        elif stem.startswith("encoder.blocks."):
            layer, part = stem.removeprefix("encoder.blocks.").split(".", 1)
            published[f"encoder.encoder.layer.{layer}.{blocks[part]}.{kind}"] = value
        elif stem == "encoder.patch_embedding.projection":
            published[f"encoder.embeddings.patch_embeddings.projection.{kind}"] = value
        elif stem == "encoder.norm":
            published[f"encoder.layernorm.{kind}"] = value
        elif stem.startswith("predictor.conditioning_encoder."):
            index = stem.removeprefix("predictor.conditioning_encoder.")
            published[f"action_encoder.{actions[index]}.{kind}"] = value.unsqueeze(-1) if index == "0" else value
        elif key == "predictor.transformer.pos_embedding":
            published["predictor.pos_embedding"] = value
        elif stem.startswith("predictor.transformer."):
            published[key.replace(".mlp.", ".mlp.net.")] = value
        else:
            mlp, index = stem.split(".mlp.")
            name = {"projector": "projector", "predictor.output_projection": "pred_proj"}[mlp]
            published[f"{name}.net.{'3' if index == '4' else index}.{kind}"] = value
    return published


def test_weights_under_the_published_names_load_into_the_model_and_predict_the_same(tmp_path: pathlib.Path) -> None:
    model, frames, actions = build(tmp_path)
    # a class token of zeros, as a new model has, would not show the position the published one adds to it.
    torch.nn.init.normal_(model.encoder.get_parameter("class_token"))
    fresh = lewm_train.build_model(tiny_config("lewm", tmp_path)).eval()
    assert not torch.equal(fresh.encode(frames), model.encode(frames))

    published = as_published(model.state_dict())
    assert "encoder.encoder.layer.0.attention.attention.query.weight" in published

    statistics = {key: value for key, value in model.state_dict().items() if "." not in key}
    fresh.load_state_dict({**statistics, **from_official(published)}, strict=True)

    torch.testing.assert_close(fresh.encode(frames), model.encode(frames), atol=1e-4, rtol=0)
    latents = model.encode(frames)[:, :3]
    assert_each_action_matters(lambda taken: model.predict(latents, taken), actions)
    torch.testing.assert_close(fresh.predict(latents, actions), model.predict(latents, actions))


def test_the_first_action_layer_of_the_cube_config_has_the_width_of_the_authors() -> None:
    model = lewm_train.build_model(shipped_config("lewm/configs/cube_LeWM.yaml", []))

    assert model.predictor.get_parameter("conditioning_encoder.0.weight").shape == (10, 25)


def import_published(tmp_path: pathlib.Path, *overrides: str) -> tuple[pathlib.Path, dict[str, torch.Tensor]]:
    """Imports a tiny model under its published names with the import command.

    Returns the directory of the run and the state of the model.
    """

    torch.manual_seed(1)
    model = lewm_train.build_model(shipped_config(LEWM_CONFIG, lewm_overrides(tmp_path)))
    randomise(model)
    state = model.state_dict()
    state["predictor.output_projection.mlp.1.num_batches_tracked"].fill_(70)
    state["projector.mlp.1.num_batches_tracked"].fill_(70)
    folder = tmp_path / "downloads" / "lewm-tiny"
    folder.mkdir(parents=True)
    torch.save(as_published(state), folder / "weights.pt")
    settings = [*lewm_overrides(tmp_path), "run.name=published", *overrides]
    with pytest.MonkeyPatch.context() as monkeypatch:
        run_cli(monkeypatch, import_weights.main, "lewm/pusht_LeWM", str(folder), *settings)
    return tmp_path / "runs" / "published", state


def test_an_imported_run_gives_the_latents_and_predictions_of_the_published_model(
    lewm_run: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    run_dir, state = import_published(tmp_path)

    config, checkpoint = run.load_trained(run_dir)
    imported = lewm_train.load_world_model(config, checkpoint, CPU)

    # weights.pt holds no action statistics. A run trained on the same episodes has the right ones.
    trained = torch.load(lewm_run / "ckpt.pt")["model"]
    statistics = {key: trained[key] for key in ("action_mean", "action_std")}
    assert all(torch.equal(checkpoint["model"][key], value) for key, value in statistics.items())
    original = lewm_train.build_model(config).eval()
    original.load_state_dict({**state, **statistics})
    generator = torch.Generator().manual_seed(0)
    frames = torch.randint(0, 256, (2, 3, 3, 28, 28), dtype=torch.uint8, generator=generator)
    actions = torch.randn(2, 3, 10, generator=generator)
    latents = original.encode(frames)
    torch.testing.assert_close(imported.encode(frames), latents, atol=1e-4, rtol=0)
    assert_each_action_matters(lambda taken: imported.predict(latents, taken), actions)
    torch.testing.assert_close(imported.predict(latents, actions), original.predict(latents, actions))


def test_an_imported_run_records_where_it_came_from_and_the_steps_its_weights_count(tmp_path: pathlib.Path) -> None:
    run_dir, _ = import_published(tmp_path)

    config, checkpoint = run.load_trained(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())

    assert config["imported_from"] == checkpoint["config"]["imported_from"] == "lewm-tiny"
    assert (checkpoint["epoch"], checkpoint["step"]) == (None, 70)
    assert meta["kind"] == "world" and meta["trained_on_held_out_episodes"] is True


def test_an_imported_run_says_nothing_of_held_out_episodes_if_its_method_does_not(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    silent = dataclasses.replace(variants.METHODS["lewm"], imported_weights_saw_held_out_episodes=False)
    monkeypatch.setitem(variants.METHODS, "lewm", silent)

    run_dir, _ = import_published(tmp_path)

    assert "trained_on_held_out_episodes" not in json.loads((run_dir / "meta.json").read_text())


def test_weights_of_another_patch_size_are_refused_in_one_line_before_a_run_is_made(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        import_published(tmp_path, "model.patch_size=7")

    error = capsys.readouterr().err.splitlines()[-1]
    assert "encoder.position_embedding is [1, 4, 16] in the file, [1, 16, 16] in the model" in error
    assert not (tmp_path / "runs").exists()


def test_a_method_that_cannot_import_is_refused_in_one_line(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, import_weights.main, "ijepa/cifar10_IJEPA", str(tmp_path))

    assert "variant 'ijepa' has no import_weights" in capsys.readouterr().err.splitlines()[-1]


def test_the_viewer_lists_an_imported_run_as_finished_and_apart_from_a_trained_one_of_its_config(
    lewm_run: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    run_dir, _ = import_published(tmp_path)
    shutil.copytree(lewm_run, run_dir.parent / lewm_run.name)
    viewer = server.Viewer(("127.0.0.1", 0), run_dir.parent)
    try:
        trained, imported = [viewer.summary(name) for name in viewer.names()]
    finally:
        viewer.server_close()

    assert (imported["name"], imported["kind"], imported["status"]) == ("published", "world", "finished")
    assert imported["group"] != trained["group"]


def test_results_shows_an_imported_run_and_a_trained_one_of_its_config_in_two_rows(
    lewm_run_dir: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_dir, _ = import_published(tmp_path)
    for path in (lewm_run_dir, run_dir):
        run_cli(monkeypatch, eval_cli.main, str(path), "rollout", "windows=4", "--device", "cpu")
    capsys.readouterr()

    run_cli(monkeypatch, results.main, str(lewm_run_dir), str(run_dir))

    lines = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert lines[0][:4] == ["imported_from", "kind", "metric", "n"]
    assert {(line[0], line[3]) for line in lines if "rollout" in line} == {("-", "1"), ("lewm-tiny", "1")}


@pytest.mark.parametrize(
    ("name", "changed"),
    [
        ("cube", {"model": {"action_dimension": 5}}),
        ("reacher", {}),
        ("scene", {"model": {"action_dimension": 5}}),
        ("tworoom", {}),
    ],
)
def test_a_lewm_config_differs_from_the_pusht_one_only_in_its_run_its_data_and_what_its_environment_needs(
    name: str, changed: dict[str, dict[str, int]]
) -> None:
    pusht, other = (
        shipped_config("lewm/configs/pusht_LeWM.yaml", []),
        shipped_config(f"lewm/configs/{name}_LeWM.yaml", []),
    )

    assert other["run"]["name"] == f"lewm_{name}" and other["data"]["path"] != pusht["data"]["path"]
    pusht["run"]["name"], pusht["data"]["path"] = other["run"]["name"], other["data"]["path"]
    for section, values in changed.items():
        pusht[section].update(values)
    assert other == pusht
