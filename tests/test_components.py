"""Parts chosen by name: the registries, the prediction losses, and I-JEPA built from config names."""

import math
import pathlib
import re
from typing import Any

import pytest
import torch
import yaml
from torch import nn

from jepa_playground import components, encoder, example, losses, parts, targets, training
from jepa_playground.predictor import Positions
from jepa_playground.variants.ijepa import train as ijepa_train
from jepa_playground.variants.vjepa import train as vjepa_train
from jepa_playground.variants.vjepa2 import train as vjepa2_train
from jepa_playground.variants.vjepa2 import train_ac
from tests.conftest import IJEPA_CONFIG, TINY_IMAGE_MODEL, as_overrides, read_jsonl, shipped_config
from tests.test_bench import tiny_config
from tests.test_train_smoke import AC_CONFIG, VJEPA2_CONFIG, VJEPA_CONFIG, run_main

CPU = torch.device("cpu")
# differences of 0.5 and 2.0
PREDICTION, TARGET = torch.tensor([[0.5, 2.0]]), torch.zeros(1, 2)


@pytest.mark.parametrize(("name", "expected"), [("smooth_l1", 0.8125), ("l1", 1.25), ("mse", 2.125)])
def test_a_prediction_loss_averages_its_error_over_every_element(name: str, expected: float) -> None:
    assert components.PREDICTION_LOSSES[name](PREDICTION, TARGET).item() == pytest.approx(expected)


DEVICES = [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", components.PREDICTION_LOSSES)
def test_a_prediction_loss_of_slices_along_time_and_its_gradient_are_those_of_copies(name: str, device: str) -> None:
    torch.manual_seed(0)
    loss = components.PREDICTION_LOSSES[name]
    prediction = torch.randn(2, 4, 3, 5, device=device, requires_grad=True)
    target = torch.randn(2, 4, 3, 5, device=device)

    sliced = loss(prediction[:, 1:], target[:, :-1])
    copied = loss(prediction[:, 1:].clone(), target[:, :-1].clone())

    assert torch.equal(sliced, copied)
    gradients = (torch.autograd.grad(value, prediction)[0] for value in (sliced, copied))
    assert torch.equal(*gradients)


def test_combine_averages_the_losses_and_the_penalties_and_weights_only_the_penalties() -> None:
    one, two, three, six = torch.tensor([1.0, 2.0, 3.0, 6.0])

    terms = losses.combine([one, three], [two, six], 0.25)

    assert {name: term.item() for name, term in terms.items()} == {
        "loss": 3.0,
        "prediction_loss": 2.0,
        "regularizer_loss": 4.0,
    }
    assert losses.combine([one, three], [], 0.25) == dict.fromkeys(("loss", "prediction_loss"), torch.tensor(2.0))


def test_lookup_returns_the_part_and_refuses_an_unknown_name_with_the_key_and_the_known_names() -> None:
    assert components.lookup(components.PREDICTION_LOSSES, "mse", "loss.prediction") is losses.mse

    with pytest.raises(ValueError, match=r"^loss\.prediction is 'huber'; use one of: smooth_l1, l1, mse\.$"):
        components.lookup(components.PREDICTION_LOSSES, "huber", "loss.prediction")


CHOICES = [
    "model.encoder",
    "model.projector",
    "model.predictor",
    "loss.prediction",
    "loss.target",
    "loss.target_normalization",
    "loss.regularizer",
    "loss.regularizer_input",
]


@pytest.mark.parametrize("key", CHOICES)
def test_ijepa_is_not_built_from_a_part_that_is_not_registered(key: str) -> None:
    config = shipped_config(IJEPA_CONFIG, [f"{key}=mystery"])

    with pytest.raises(ValueError, match=f"^{re.escape(key)} is 'mystery'; use one of: "):
        ijepa_train.build_model(config)


def test_vjepa_is_not_built_from_a_prediction_loss_that_is_not_registered() -> None:
    with pytest.raises(ValueError, match=r"^loss\.prediction is 'mystery'; use one of: "):
        vjepa_train.build_model(shipped_config(VJEPA_CONFIG, ["loss.prediction=mystery"]))


# no two values are equal and none is a default, so a builder that reads the wrong key builds the wrong size.
MODEL = {
    "encoder": "vit",
    "predictor": "transformer",
    "image_size": 35,
    "patch_size": 5,
    "embedding_dimension": 48,
    "depth": 2,
    "num_heads": 8,
    "predictor_dimension": 64,
    "predictor_depth": 3,
    "predictor_num_heads": 4,
}


def blocks(part: nn.Module) -> list[encoder.Block]:
    return [module for module in part.modules() if isinstance(module, encoder.Block)]


def block_settings(part: nn.Module) -> list[tuple[int, int, int | None]]:
    """Returns (width, heads, RoPE grid size) of each block."""

    return [
        (block.norm1.weight.numel(), block.attention.num_heads, block.attention.rope_grid_size)
        for block in blocks(part)
    ]


@pytest.mark.parametrize(("name", "rope_grid_size"), [("vit", None), ("vit_rope", 7)])
def test_build_encoder_builds_the_named_encoder_at_the_size_the_config_gives(
    name: str, rope_grid_size: int | None
) -> None:
    vit = components.build_encoder({**MODEL, "encoder": name})

    assert vit(torch.zeros(1, 3, 35, 35)).shape == (1, 49, 48)
    assert vit.patch_embedding.projection.kernel_size == (5, 5)
    assert block_settings(vit) == [(48, 8, rope_grid_size)] * 2


def test_build_encoder_takes_what_the_method_decides() -> None:
    torch.manual_seed(0)
    scaled = components.build_encoder(MODEL)
    torch.manual_seed(0)
    plain = components.build_encoder(MODEL, rescale=False)
    second_scaled, second_plain = (blocks(vit)[1].attention.project.weight for vit in (scaled, plain))
    assert torch.allclose(second_scaled * 2, second_plain)  # the second block is divided by sqrt(2 * 2)

    learned = components.build_encoder(MODEL, learned_positions=True, num_frames=12, tubelet_size=3)
    assert "position_embedding" not in dict(plain.named_parameters())
    assert dict(learned.named_parameters())["position_embedding"].shape == (1, 4 * 49, 48)


def test_build_encoder_gives_only_the_encoder_settings_which_the_method_may_overrule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Pooled(encoder.VisionTransformer):
        def __init__(self, pool: str = "attention", width: int = 32, **settings: Any) -> None:
            super().__init__(**settings)
            self.own = (pool, width)

    monkeypatch.setitem(components.ENCODERS, "pooled", Pooled)
    others = {"pool": "mean", "width": 64, "class_token": True, "drop_path": "abc"}
    model = {**MODEL, **others, "encoder": "pooled", "encoder_width": 16}

    assert components.build_encoder(model).own == ("attention", 16)
    assert components.build_encoder(model, width=8).own == ("attention", 8)
    assert components.build_encoder({**model, "encoder": "vit"}).class_token is None


@pytest.mark.parametrize(("name", "rope_grid_size"), [("transformer", None), ("transformer_rope", 7)])
def test_build_predictor_builds_the_named_predictor_at_the_size_the_config_gives(
    name: str, rope_grid_size: int | None
) -> None:
    model_config = {**MODEL, "predictor": name}
    predictor: Any = components.build_predictor(model_config, components.build_encoder(model_config))

    context_idx, target_idx = torch.arange(10)[None], torch.arange(46, 49)[None]
    assert predictor(torch.zeros(1, 10, 48), Positions(context_idx, target_idx)).shape == (1, 3, 48)
    assert block_settings(predictor) == [(64, 4, rope_grid_size)] * 3
    assert predictor.mask_token.shape == (1, 1, 64) and predictor.mask_token.any()


def test_build_projector_and_predictor_take_the_projected_width_only_from_a_projector() -> None:
    sizes = {"projector_hidden": [40], "projector_activation": "gelu", "projector_dimension": 56}
    vit = components.build_encoder(MODEL)
    context, context_idx, target_idx = torch.zeros(2, 10, 48), torch.zeros(2, 10).long(), torch.zeros(2, 3).long()
    for name, width in (("mlp", 56), ("none", 48)):
        model_config = {**MODEL, **sizes, "projector": name}

        projected = components.build_projector(model_config)(context)
        prediction = components.build_predictor(model_config, vit)(projected, Positions(context_idx, target_idx))

        assert projected.shape == (2, 10, width) and prediction.shape == (2, 3, width)


def test_build_predictor_covers_a_clip_and_takes_what_the_method_decides() -> None:
    vit = components.build_encoder(MODEL, num_frames=12, tubelet_size=3)
    predictor: Any = components.build_predictor(MODEL, vit, num_mask_tokens=4, zero_init_mask_tokens=True)

    assert predictor.position_embedding.shape == (1, 4 * 49, 64)
    assert predictor.mask_token.shape == (4, 1, 64) and not predictor.mask_token.any()


def tiny_overrides(tmp_path: pathlib.Path, loss: str) -> list[str]:
    return as_overrides(
        {
            "runtime": {"device": "cpu"},
            "data": {"data_dir": str(tmp_path / "no-data"), "batch_size": 4, "num_workers": 0, "fake_data": True},
            "model": TINY_IMAGE_MODEL,
            "loss": {"prediction": loss},
            "optimization": {"max_steps": 2},
            "run": {"dir": str(tmp_path / "runs")},
            "logging": {"log_every": 1},
        }
    )


def test_the_train_cli_refuses_an_unknown_part_before_starting_a_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, training.main, IJEPA_CONFIG, tiny_overrides(tmp_path, "huber"))

    assert exit_info.value.code == 2
    assert capsys.readouterr().err.endswith(
        "\nmain: error: loss.prediction is 'huber'; use one of: smooth_l1, l1, mse.\n"
    )
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        (
            ["loss.target=stopgrad", "optimization.ema=[0.99,1.0]"],
            "optimization.ema is only used when loss.target is ema",
        ),
        (
            ["loss.regularizer_weight=0.1"],
            "loss.regularizer_weight is only used when loss.regularizer is sigreg or vicreg",
        ),
        (
            ["loss.regularizer_input=context_and_target"],
            "loss.regularizer_input is only used when loss.regularizer is sigreg or vicreg",
        ),
        (["loss.regularizer=vicreg", "loss.sigreg_num_slices=64"], "loss.sigreg_num_slices is only used when"),
    ],
)
def test_check_refuses_an_override_that_only_a_part_not_chosen_uses(overrides: list[str], error: str) -> None:
    config = {"loss": {"target": "ema", "regularizer": "none"}, "optimization": {}}
    for override in overrides:
        if override.startswith(("loss.target=", "loss.regularizer=")):
            key, value = override.split("=")
            config["loss"][key.split(".")[1]] = value

    with pytest.raises(ValueError, match=re.escape(error)):
        components.check(config, overrides)


@pytest.mark.parametrize(
    ("heads", "count", "name"),
    [("num_heads", 3, "embedding_dimension"), ("predictor_num_heads", 5, "predictor_dimension")],
)
def test_check_refuses_heads_that_do_not_divide_their_own_width(heads: str, count: int, name: str) -> None:
    model = {"embedding_dimension": 192, "num_heads": 3, "predictor_dimension": 95, "predictor_num_heads": 5}
    components.check({"model": model})

    with pytest.raises(ValueError, match=f"model.{heads} is {count}, which does not divide model.{name}, 98."):
        components.check({"model": {**model, name: 98}})


def test_check_takes_an_override_the_chosen_part_uses_or_a_config_without_the_choice() -> None:
    config = {"loss": {"target": "ema", "regularizer": "sigreg"}}
    components.check(config, ["optimization.ema=[0.99,1.0]", "loss.regularizer_weight=0.1", "optimization.lr=1e-3"])
    components.check({"loss": {}}, ["optimization.ema=0.99"])


def test_the_train_cli_refuses_an_unused_setting_before_starting_a_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    overrides = [*tiny_overrides(tmp_path, "smooth_l1"), "loss.regularizer_weight=0.1"]
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, training.main, IJEPA_CONFIG, overrides)

    assert exit_info.value.code == 2
    assert (
        "main: error: loss.regularizer_weight is only used when loss.regularizer is sigreg or vicreg, and it is 'none'."
        in capsys.readouterr().err
    )
    assert not any(tmp_path.iterdir())


def spread(embeddings: torch.Tensor, step: int, margin: float = 1.0) -> torch.Tensor:
    """Penalises a spread over the batch that differs from margin."""

    return (embeddings.float().std(dim=0) - margin).square().mean()


class Bottleneck(nn.Sequential):
    """A linear layer to the hidden width and one from it, each followed by the activation."""

    def __init__(self, embedding_dimension: int, hidden: list[int], activation: type[nn.Module], dimension: int):
        width = hidden[0] if hidden else 4
        super().__init__(nn.Linear(embedding_dimension, width), activation(), nn.Linear(width, dimension), activation())


@pytest.fixture
def own_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Adds a part to each registry whose parts share settings, as one line in the registry does."""

    monkeypatch.setitem(components.REGULARIZERS, "spread", spread)
    monkeypatch.setitem(components.PROJECTORS, "bottleneck", Bottleneck)
    monkeypatch.setitem(targets.TARGETS, "copy", targets.Target("Also an EMA copy.", copies=True, gradient=False))
    monkeypatch.setitem(targets.TARGETS, "same", targets.Target("Also backprop.", copies=False, gradient=True))


def first_steps(monkeypatch: pytest.MonkeyPatch, config: str, overrides: list[str], path: pathlib.Path) -> list[dict]:
    """Trains config with overrides in the run directory path and returns what each step logs."""

    run_main(monkeypatch, training.main, config, [*overrides, f"run.dir={path.parent}", f"run.name={path.name}"])
    return [record for record in read_jsonl(path / "metrics.jsonl") if "loss" in record]


@pytest.mark.usefixtures("own_parts")
@pytest.mark.parametrize(
    ("chosen", "setting", "values"),
    [
        (["loss.regularizer=spread"], "loss.regularizer_weight", ("0.5", "2.0")),
        (["loss.regularizer=spread", "loss.target=same"], "loss.regularizer_input", ("context", "context_and_target")),
        (["model.projector=bottleneck"], "model.projector_hidden", ("[8]", "[12]")),
        (["model.projector=bottleneck"], "model.projector_dimension", ("8", "12")),
        (["model.projector=bottleneck", "model.projector_hidden=[]"], "model.projector_activation", ("relu", "gelu")),
        (["loss.target=copy"], "optimization.ema", ("[0.1,0.1]", "[0.9,0.9]")),
    ],
)
def test_a_registered_part_of_your_own_trains_with_its_settings_from_the_command_line_or_the_config_file(
    chosen: list[str], setting: str, values: tuple[str, str], tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged = []
    for value in values:
        overrides = [*tiny_overrides(tmp_path, "smooth_l1"), *chosen, f"{setting}={value}"]
        file = tmp_path / "own.yaml"
        file.write_text(yaml.safe_dump(shipped_config(IJEPA_CONFIG, overrides), sort_keys=False))

        typed = first_steps(monkeypatch, IJEPA_CONFIG, overrides, tmp_path / f"typed-{value}")
        written = first_steps(monkeypatch, str(file), [], tmp_path / f"written-{value}")

        assert [step["loss"] for step in typed] == [step["loss"] for step in written]
        logged.append(typed)

    # the first step comes before the EMA copy has moved.
    assert logged[0][-1]["loss"] != logged[1][-1]["loss"]
    if setting == "loss.regularizer_weight":
        for value, steps in zip(values, logged, strict=True):
            for step in steps:
                assert step["loss"] == pytest.approx(step["prediction_loss"] + float(value) * step["regularizer_loss"])


@pytest.mark.usefixtures("own_parts")
def test_a_regulariser_of_your_own_takes_its_own_argument_from_the_config(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = yaml.safe_load(pathlib.Path(example.__file__).with_name("config.yaml").read_text())
    config["loss"].update(regularizer="spread", spread_margin=0.0)
    file = tmp_path / "own.yaml"
    file.write_text(yaml.safe_dump(config, sort_keys=False))
    overrides = as_overrides(
        {"runtime": {"device": "cpu"}, "model": TINY_IMAGE_MODEL, "optimization": {"max_steps": 1}}
    )

    [zero] = first_steps(monkeypatch, str(file), overrides, tmp_path / "written")
    [three] = first_steps(monkeypatch, str(file), [*overrides, "loss.spread_margin=3.0"], tmp_path / "typed")

    # E(s - 3)^2 = E s^2 - 6 E s + 9 with 0 <= E s <= sqrt(E s^2)
    squares = zero["regularizer_loss"]
    assert 0 < squares < 1
    assert squares + 9 - 6 * math.sqrt(squares) - 1e-4 <= three["regularizer_loss"] < squares + 9


@pytest.mark.usefixtures("own_parts")
@pytest.mark.parametrize(
    ("loss", "override", "error"),
    [
        (
            {"regularizer": "none"},
            "loss.regularizer_weight=0.1",
            "loss.regularizer_weight is only used when loss.regularizer is sigreg or vicreg or spread, "
            "and it is 'none'.",
        ),
        (
            {"regularizer": "vicreg"},
            "loss.spread_margin=2.0",
            "loss.spread_margin is only used when loss.regularizer is spread, and it is 'vicreg'.",
        ),
        (
            {"target": "same"},
            "optimization.ema=[0.9,1.0]",
            "optimization.ema is only used when loss.target is ema or copy, and it is 'same'.",
        ),
    ],
)
def test_the_refusal_of_an_unused_setting_names_the_parts_of_your_own_that_use_it(
    loss: dict[str, str], override: str, error: str
) -> None:
    with pytest.raises(ValueError, match=f"^{re.escape(error)}$"):
        components.check({"loss": loss}, [override])


@pytest.mark.usefixtures("own_parts")
def test_a_setting_of_a_single_built_in_regulariser_is_refused_for_one_of_your_own() -> None:
    components.check({"loss": {"regularizer": "spread"}}, ["loss.regularizer_weight=0.1"])

    error = "loss.sigreg_num_slices is only used when loss.regularizer is sigreg, and it is 'spread'."
    with pytest.raises(ValueError, match=f"^{re.escape(error)}$"):
        components.check({"loss": {"regularizer": "spread"}}, ["loss.sigreg_num_slices=8"])


@pytest.mark.usefixtures("own_parts")
def test_regularising_the_embeddings_of_an_ema_copy_of_your_own_is_refused_whatever_gradient_it_declares(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(targets.TARGETS, "trained_copy", targets.Target("A copy.", copies=True, gradient=True))
    overrides = [*tiny_overrides(tmp_path, "smooth_l1"), "loss.regularizer=vicreg", "loss.target=trained_copy"]

    with pytest.raises(SystemExit):
        run_main(monkeypatch, training.main, IJEPA_CONFIG, [*overrides, "loss.regularizer_input=context_and_target"])

    error = (
        "error: loss.regularizer_input is 'context_and_target', which needs loss.target=backprop or same: with "
        "'trained_copy' no gradient reaches the target's embeddings."
    )
    assert capsys.readouterr().err.splitlines()[-1].endswith(error)
    assert not (tmp_path / "runs").exists()


def test_a_projector_of_your_own_that_cannot_be_given_its_settings_is_refused_before_a_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Narrow(nn.Linear):
        def __init__(self, embedding_dimension: int, dimension: int) -> None:
            super().__init__(embedding_dimension, dimension)

    monkeypatch.setitem(components.PROJECTORS, "narrow", Narrow)

    with pytest.raises(SystemExit):
        run_main(
            monkeypatch,
            training.main,
            IJEPA_CONFIG,
            [*tiny_overrides(tmp_path, "smooth_l1"), "model.projector=narrow"],
        )

    error = (
        "error: model.projector is 'narrow', which must take the width of the embeddings, then hidden, activation and "
        "dimension by name: got an unexpected keyword argument 'hidden'."
    )
    assert capsys.readouterr().err.splitlines()[-1].endswith(error)
    assert not (tmp_path / "runs").exists()


@pytest.mark.usefixtures("own_parts")
def test_the_parts_command_names_parts_of_your_own_among_those_a_setting_needs() -> None:
    needed = "loss.regularizer is sigreg or vicreg or spread, and loss.target is backprop or same"
    assert needed in parts.takers("loss.regularizer_input", "context_and_target")


def test_vjepa2_ac_takes_its_encoder_and_prediction_loss_from_the_registries(tmp_path: pathlib.Path) -> None:
    config = tiny_config("vjepa2_ac", tmp_path)
    assert train_ac.build(config, CPU)[0].prediction_loss is losses.l1

    logged = {}
    for name in ("l1", "mse"):
        torch.manual_seed(0)
        model, _, loader = train_ac.build({**config, "loss": {**config["loss"], "prediction": name}}, CPU)
        logged[name] = train_ac.training_step(model, next(iter(loader)), 0)["loss"].item()
    assert logged["l1"] != logged["mse"]

    with pytest.raises(ValueError, match=r"^model\.encoder is 'mystery'; use one of: vit, vit_rope\.$"):
        train_ac.load_frozen_encoder(None, {**config["model"], "encoder": "mystery"})


@pytest.mark.parametrize(
    ("train", "config_path"),
    [(ijepa_train, IJEPA_CONFIG), (vjepa_train, VJEPA_CONFIG), (vjepa2_train, VJEPA2_CONFIG), (train_ac, AC_CONFIG)],
    ids=["ijepa", "vjepa", "vjepa2", "vjepa2_ac"],
)
def test_the_predictor_takes_its_own_number_of_heads(train: Any, config_path: str) -> None:
    config = shipped_config(config_path, ["model.predictor_num_heads=8", "model.predictor_depth=1", "model.depth=1"])
    data = {**config["data"], "fake_data": True, "num_episodes": 32}

    model = train.build({**config, "data": data, "encoder_checkpoint": None}, CPU, "pretrain")[0]

    heads = {name: [block.attention.num_heads for block in blocks(part)] for name, part in model.named_children()}
    assert heads.pop("predictor") == [8]
    assert {count for counts in heads.values() for count in counts} == {3}


def test_vjepa2_ac_loads_the_encoder_of_a_run_that_kept_no_ema_copy(tmp_path: pathlib.Path) -> None:
    ac_model = tiny_config("vjepa2_ac", tmp_path)["model"]
    config = tiny_config("vjepa2", tmp_path)
    config = {**config, "loss": {**config["loss"], "target": "stopgrad"}}
    trained = vjepa_train.build_model({**config, "model": {**config["model"], "num_frames": 4}})
    torch.save({"model": trained.state_dict()}, tmp_path / "ckpt.pt")

    vit = train_ac.load_frozen_encoder(str(tmp_path / "ckpt.pt"), ac_model)

    expected = trained.context_encoder.state_dict()
    assert all(torch.equal(value, expected[key]) for key, value in vit.state_dict().items())
    assert not any(parameter.requires_grad for parameter in vit.parameters())


def test_vjepa2_ac_builds_an_encoder_of_your_own_with_the_setting_its_checkpoint_was_trained_with(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Scaled(encoder.VisionTransformer):
        def __init__(self, gain: float = 1.0, **settings: Any) -> None:
            super().__init__(**settings)
            self.gain = gain

    monkeypatch.setitem(components.ENCODERS, "scaled", Scaled)
    config = tiny_config("vjepa2_ac", tmp_path)
    torch.save({"config": {"model": {"encoder": "scaled", "encoder_gain": 3.0}}}, tmp_path / "ckpt.pt")
    config["encoder_checkpoint"] = str(tmp_path / "ckpt.pt")

    train_ac.resolve(config)

    assert train_ac.load_frozen_encoder(None, config["model"]).gain == 3.0


def test_vjepa2_ac_gives_a_prediction_loss_of_your_own_its_setting(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def scaled(prediction: torch.Tensor, target: torch.Tensor, gain: float = 1.0) -> torch.Tensor:
        return gain * losses.l1(prediction, target)

    monkeypatch.setitem(components.PREDICTION_LOSSES, "scaled", scaled)
    config = tiny_config("vjepa2_ac", tmp_path)

    logged = []
    for loss in ({"prediction": "l1"}, {"prediction": "scaled", "scaled_gain": 4.0}):
        torch.manual_seed(0)
        model, _, loader = train_ac.build({**config, "loss": {**config["loss"], **loss}}, CPU)
        logged.append(train_ac.training_step(model, next(iter(loader)), 0)["loss"].item())

    assert logged[1] == pytest.approx(4 * logged[0])


def test_a_prediction_loss_of_your_own_gets_each_of_its_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    def line(prediction: torch.Tensor, target: torch.Tensor, slope: float = 1.0, offset: float = 0.0) -> torch.Tensor:
        return slope * losses.l1(prediction, target) + offset

    monkeypatch.setitem(components.PREDICTION_LOSSES, "line", line)
    config = {"prediction": "line", "line_slope": 2.0, "line_offset": 3.0}

    assert components.build_loss_part(config, "loss.prediction")(PREDICTION, TARGET).item() == 5.5
