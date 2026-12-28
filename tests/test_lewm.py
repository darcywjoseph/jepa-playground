"""LeWM: what its loss and rollout compute, and a tiny run trained and evaluated through the commands."""

import functools
import json
import math
import pathlib
import shutil
import sys

import pytest
import torch

from jepa_playground import results, training
from jepa_playground.config import load_config
from jepa_playground.data import normalised
from jepa_playground.data.episodes import Episodes, append_episodes, split_episodes
from jepa_playground.eval import __main__ as eval_cli
from jepa_playground.eval import visualize, world
from jepa_playground.variants.lewm import train as lewm_train
from jepa_playground.variants.lewm.model import from_official
from jepa_playground.world_model import WorldModel
from tests.conftest import VARIANTS, assert_each_action_matters, randomise, shipped_config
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
    alone, _ = split_episodes(episodes, config["data"]["test_fraction"], config["data"]["split_seed"])
    assert training_windows.indices == alone.indices and len(training_windows.episodes) == 5
    trained_on = episodes.columns["pixels"].flatten(1)
    assert not (held_out[0]["pixels"].flatten(1)[:, None] == trained_on).all(dim=-1).any()


def held_out_of_forty(*overrides: str) -> list[int]:
    episodes = Episodes.from_episodes([{"action": torch.zeros(2, 2)} for _ in range(40)], 1, 1)
    return lewm_train.split(shipped_config(LEWM_CONFIG, [*overrides]), episodes)[1].episodes.tolist()


def test_every_run_seed_holds_out_the_same_episodes() -> None:
    assert held_out_of_forty("run.seed=0") == held_out_of_forty("run.seed=1")


def test_another_split_seed_holds_out_other_episodes() -> None:
    assert set(held_out_of_forty("data.split_seed=0")) != set(held_out_of_forty("data.split_seed=1"))


def test_split_seed_0_holds_out_what_run_seed_0_did_before_there_was_a_split_seed() -> None:
    assert held_out_of_forty("data.split_seed=0") == [4, 16, 21, 5]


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


@pytest.mark.parametrize(
    ("name", "changed"),
    [
        ("cube", {"model": {"action_dimension": 5}}),
        ("reacher", {}),
        ("scene", {"model": {"action_dimension": 5}}),
        ("tworoom", {"views": {"num_frames": 2}}),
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
