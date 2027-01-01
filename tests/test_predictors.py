"""The predictors that read a conditioning: what reaches them, what they may see, and how the config picks one."""

import dataclasses
import pathlib
from typing import Any

import pytest
import torch
import yaml
from torch import nn

from jepa_playground import collect, components, targets, training, variants
from jepa_playground.encoder import VisionTransformer
from jepa_playground.eval import __main__ as eval_cli
from jepa_playground.predictor import (
    BlockCausalPredictor,
    CausalAdaLNPredictor,
    CausalAttention,
    ConditionalBlock,
    NoPredictor,
    Positions,
)
from jepa_playground.variants.lewm import train as lewm_train
from jepa_playground.variants.lewm.model import LeWM
from jepa_playground.variants.vjepa2 import train_ac
from jepa_playground.variants.vjepa2.model_ac import VJEPA2AC, ac_loss
from tests.conftest import randomise, read_jsonl, run_cli, shipped_config
from tests.test_bench import tiny_config
from tests.test_resume import lewm_overrides
from tests.test_train_smoke import LEWM_CONFIG, run_main

CPU = torch.device("cpu")


class Recorder(nn.Module):
    """A predictor that keeps the conditioning of every call and predicts the context."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[Any] = []

    def forward(
        self, context: torch.Tensor, positions: Positions | None = None, conditioning: torch.Tensor | None = None
    ) -> torch.Tensor:
        assert positions is None and conditioning is not None
        self.seen.append(conditioning.tolist())
        return context


class FrameValue(nn.Module):
    """An encoder whose class token is the first pixel of the frame."""

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return frames[:, :1, :1, 0]


def lewm(predictor: nn.Module, **settings: Any) -> LeWM:
    """LeWM whose latent is a frame's first pixel, without a penalty."""

    return LeWM(FrameValue(), nn.Identity(), predictor, 2, regularizer=None, action_block=1, **settings)


def frames_of(values: list[float]) -> torch.Tensor:
    """One window [1, T, 3, 1, 1] of single-pixel frames."""

    return torch.tensor(values).view(1, -1, 1, 1, 1).expand(-1, -1, 3, -1, -1)


@pytest.mark.parametrize("shape", [(1, 2, 1), (1, 1, 2), (1, 3, 2), (2,)])
def test_lewm_refuses_actions_that_are_not_one_of_its_width_for_each_latent(shape: tuple[int, ...]) -> None:
    model = lewm(Recorder())

    with pytest.raises(ValueError, match=r"actions must be \[1, 2, 2\], one for each latent"):
        model.predict(torch.zeros(1, 2, 1), torch.zeros(shape))


def test_vjepa2_ac_gives_its_predictor_the_action_then_the_state_of_each_frame() -> None:
    recorder = Recorder()
    model = VJEPA2AC(nn.Identity(), recorder, lambda states, actions: states + actions, 2)  # type: ignore[arg-type]
    actions = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    states = torch.tensor([[[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]]])

    ac_loss(recorder, torch.randn(1, 3, 4, 6), actions, states, rollout_steps=2)

    both = [[[1.0, 2.0, 10.0, 20.0], [3.0, 4.0, 30.0, 40.0]]]
    assert recorder.seen == [both, both]  # the teacher-forced pass, then the second step of the rollout

    recorder.seen.clear()
    model.rollout(torch.randn(1, 1, 4, 6), actions[:, None], states[:, :1])
    # the state after the first action is (10, 20) + (1, 2).
    assert recorder.seen == [[[[1.0, 2.0, 10.0, 20.0]]], [[[1.0, 2.0, 10.0, 20.0], [3.0, 4.0, 11.0, 22.0]]]]


def test_block_causal_reads_the_first_columns_as_the_action_and_the_rest_as_the_state() -> None:
    predictor = BlockCausalPredictor(1, 12, 18, depth=1, num_heads=3, action_dimension=2, state_dimension=3)
    seen = {}
    for name in ("action_encoder", "state_encoder"):
        predictor.get_submodule(name).register_forward_hook(
            lambda _, given, out, name=name: seen.update({name: given[0].tolist()})
        )

    predictor(torch.zeros(1, 2, 1, 12), conditioning=torch.arange(10.0).view(1, 2, 5))

    assert seen == {"action_encoder": [[[0, 1], [5, 6]]], "state_encoder": [[[2, 3, 4], [7, 8, 9]]]}


def test_vjepa2_ac_layer_norms_each_prediction_before_it_is_scored_or_fed_back() -> None:
    def predictor(context: torch.Tensor, positions: Positions | None, conditioning: torch.Tensor) -> torch.Tensor:
        return 5 * context + 7

    up, down = [-1.0, 1.0], [1.0, -1.0]  # layer norm keeps both, and takes 5 * up + 7 = (2, 12) back to up
    zeros = torch.zeros(1, 3, 2)
    teacher, rolled = ac_loss(
        predictor, torch.tensor([up, down, down]).view(1, 3, 1, 2), zeros[:, :2], zeros, rollout_steps=2
    )
    # teacher forcing predicts up then down and misses frame 1 by 2. The rollout predicts up twice and misses both.
    assert (teacher.item(), rolled.item()) == pytest.approx((1.0, 2.0), abs=1e-4)

    model = VJEPA2AC(nn.Identity(), predictor, lambda states, actions: states, 2)  # type: ignore[arg-type]
    imagined = model.rollout(torch.tensor(up).view(1, 1, 1, 2), torch.zeros(1, 1, 2, 2), zeros[:, :1])
    torch.testing.assert_close(imagined.flatten(), torch.tensor([*up, *up]), atol=1e-4, rtol=0)


def test_block_causal_predicts_each_frame_token_as_a_token_by_token_reference_does() -> None:
    grid, steps = 2, 3
    torch.manual_seed(0)
    predictor = BlockCausalPredictor(grid, 12, 36, depth=2, num_heads=3, action_dimension=2, state_dimension=3)
    randomise(predictor)
    context, conditioning = torch.randn(2, steps, grid * grid, 12), torch.randn(2, steps, 5)

    tokens, places = [], []  # a place is (frame, row, column); the action and the state sit at the frame's corner
    for step in range(steps):
        tokens += [
            predictor.action_encoder(conditioning[:, step, :2]),
            predictor.state_encoder(conditioning[:, step, 2:]),
        ]
        places += [(step, 0, 0), (step, 0, 0)]
        for row in range(grid):
            for column in range(grid):
                tokens.append(predictor.input_projection(context[:, step, grid * row + column]))
                places.append((step, row, column))
    x = torch.stack(tokens, dim=1)
    index = torch.tensor([[grid * grid * step + grid * row + column for step, row, column in places]] * 2)
    sees = torch.tensor([[seen <= step for seen, *_ in places] for step, *_ in places])
    for block in predictor.blocks:
        x = block(x, index, sees)
    outputs = predictor.output_projection(predictor.norm(x))
    expected = [[outputs[:, 6 * step + 2 + patch] for patch in range(4)] for step in range(steps)]

    predicted = predictor(context, conditioning=conditioning)
    torch.testing.assert_close(predicted, torch.stack([torch.stack(frame, 1) for frame in expected], 1))


def test_a_conditional_block_shifts_scales_and_gates_attention_then_the_mlp() -> None:
    block = ConditionalBlock(2, num_heads=1, head_dimension=2, mlp_dimension=2, dropout=0.0)
    block.attn = block.mlp = nn.Identity()  # type: ignore[assignment]
    x = torch.randn(1, 3, 2)
    assert torch.equal(block(x, x), x)  # every gate starts at zero
    with torch.no_grad():  # shift, scale and gate of attention, then of the MLP, the same for both numbers
        block.adaLN_modulation[1].bias.copy_(  # type: ignore[union-attr, operator]
            torch.tensor([1.0, 2.0, 10.0, 4.0, 5.0, 100.0]).repeat_interleave(2)
        )

    out = block(torch.tensor([[[1.0, 3.0]]]), torch.zeros(1, 1, 2))

    # both norms give (-1, 1). Attention adds 10 * (-1 * 3 + 1, 1 * 3 + 1), which makes (-19, 43), and the MLP adds
    # 100 * (-1 * 6 + 4, 1 * 6 + 4).
    torch.testing.assert_close(out, torch.tensor([[[-219.0, 1043.0]]]), atol=1e-2, rtol=0)


def test_dropout_in_training_drops_whole_attention_weights_and_doubles_the_rest_at_a_half() -> None:
    torch.manual_seed(0)
    attention = CausalAttention(4, num_heads=8, head_dimension=3, dropout=0.5)
    attention.to_out = nn.Identity()  # type: ignore[assignment]
    x = torch.randn(16, 1, 4)  # one frame, so each head has one weight, 1

    kept = attention.eval()(x)
    ratio = (attention.train()(x) / kept).unflatten(-1, (8, 3))

    torch.testing.assert_close(ratio, ratio[..., :1].round().expand_as(ratio))
    assert set(ratio.round().flatten().tolist()) == {0.0, 2.0}


def test_lewm_gives_its_predictor_the_normalised_actions_in_order() -> None:
    recorder = Recorder()
    model = lewm(recorder)
    model.action_mean.copy_(torch.tensor([1.0, 10.0]))
    model.action_std.copy_(torch.tensor([2.0, 5.0]))
    actions = torch.tensor([[[3.0, 20.0], [1.0, 5.0], [torch.nan, torch.nan]]])

    model(frames_of([0.0, 1.0, 2.0, 3.0]), actions)

    # (3 - 1) / 2 and (20 - 10) / 5, then 0 and (5 - 10) / 5.
    assert recorder.seen == [[[[1.0, 2.0], [0.0, -1.0], [0.0, 0.0]]]]


class AddsUp(nn.Module):
    """Predicts for each frame the sum of the frames up to it and the action taken at it, 0 where there is none."""

    def forward(self, context: torch.Tensor, positions: Any = None, conditioning: Any = None) -> torch.Tensor:
        return context.cumsum(dim=1) + conditioning[..., :1]


def test_lewm_is_scored_on_the_frame_each_action_leads_to() -> None:
    model = lewm(AddsUp())
    # 1 + 1 = 2, 1 + 2 + 2 = 5 and 1 + 2 + 5 - 4 = 4. The second number of an action is not read.
    frames, actions = frames_of([1.0, 2.0, 5.0, 4.0]), torch.tensor([[[1.0, 9.0], [2.0, 9.0], [-4.0, 9.0]]])

    assert model(frames, actions)["loss"].item() == 0
    # each guess gets the action of the frame after, and the last that of the first: 1, -6 and 5 too far.
    assert model(frames, actions.roll(-1, dims=1))["loss"].item() == pytest.approx((1 + 36 + 25) / 3)


def test_a_rollout_of_lewm_adds_each_guess_to_a_history_that_forgets_the_oldest_frame() -> None:
    model = lewm(AddsUp(), history_size=2)
    first = torch.tensor([1.0, 10.0, 100.0, 1000.0])
    actions = torch.stack([first, torch.zeros(4)], dim=1).view(1, 1, 4, 2)

    # from the last frame seen, 3: 3 + 1 = 4, 3 + 4 + 10 = 17, 4 + 17 + 100 = 121 and 17 + 121 + 1000 = 1138.
    imagined = model.rollout(torch.tensor([[[7.0], [3.0]]]), actions)

    assert imagined.flatten().tolist() == [4, 17, 121, 1138]
    assert model.cost(imagined, torch.tensor([[1140.0]])).item() == 4


@pytest.mark.parametrize(("regularize_target", "penalty"), [(True, 40 / 4), (False, 12 / 3)])
def test_the_regulariser_of_lewm_sees_every_frame_or_all_but_the_last(regularize_target: bool, penalty: float) -> None:
    seen = []

    def mean(latents: torch.Tensor, step: int) -> torch.Tensor:
        seen.append((latents.flatten().tolist(), step))
        return latents.mean()

    model = LeWM(
        FrameValue(),
        nn.Identity(),
        NoPredictor(),
        2,
        regularizer=mean,
        regularizer_weight=0.5,
        regularize_target=regularize_target,
        action_block=1,
    )
    windows = torch.cat([frames_of([0.0, 2.0, 4.0, 20.0]), frames_of([2.0, 6.0, 10.0, 36.0])])

    terms = model(windows, torch.zeros(2, 3, 2), step=7)

    # one penalty per time step, over the windows: 1, 4, 7 and 28.
    steps = [([0.0, 2.0], 7), ([2.0, 6.0], 7), ([4.0, 10.0], 7), ([20.0, 36.0], 7)]
    assert seen == steps[: 4 if regularize_target else 3]
    changes = (4 + 4 + 256 + 16 + 16 + 676) / 6
    assert terms["regularizer_loss"].item() == penalty
    assert terms["prediction_loss"].item() == pytest.approx(changes)
    assert terms["loss"].item() == pytest.approx(changes + 0.5 * penalty)


def test_lewm_refuses_targets_from_an_ema_copy() -> None:
    with pytest.raises(ValueError, match="no EMA copy"):
        LeWM(FrameValue(), nn.Identity(), NoPredictor(), 2, target=targets.EMA, action_block=1)


def test_lewm_without_a_predictor_scores_the_change_between_frames_and_imagines_none() -> None:
    model = lewm(NoPredictor())

    terms = model(frames_of([0.0, 1.0, 3.0, 7.0]), torch.randn(1, 3, 2))
    imagined = model.rollout(torch.tensor([[[5.0], [2.0]]]), torch.randn(1, 3, 4, 2))

    assert terms["loss"].item() == 7.0  # (1 + 4 + 16) / 3
    assert imagined.shape == (1, 3, 4, 1) and (imagined == 2).all()
    assert model.cost(imagined, torch.tensor([[5.0]])).tolist() == [[9.0] * 3]


FRAMES = 4
CONDITIONAL: dict[str, tuple[dict[str, Any], tuple[int, ...]]] = {
    "causal_adaln": (
        {
            **{"depth": 2, "num_heads": 3, "head_dimension": 5, "mlp_dimension": 20, "dropout": 0.1},
            **{"output_hidden": 7, "smoothed_dimension": 10},
        },
        (12,),
    ),
    "block_causal": ({"dimension": 18, "depth": 2, "num_heads": 3}, (4, 12)),
}


@pytest.mark.parametrize("name", CONDITIONAL)
def test_a_frame_sees_its_own_and_earlier_inputs_and_none_of_a_later_frame(name: str) -> None:
    settings, shape = CONDITIONAL[name]
    torch.manual_seed(0)
    vit = VisionTransformer(image_size=8, patch_size=4, embedding_dimension=12, depth=1, num_heads=2)
    model_config = {
        "predictor": name,
        "embedding_dimension": 12,
        **{f"predictor_{key}": value for key, value in settings.items()},
    }
    predictor = components.build_predictor(
        model_config, vit, action_dimension=2, state_dimension=3, history_size=FRAMES
    ).eval()
    randomise(predictor)
    context, conditioning = torch.randn(2, FRAMES, *shape), torch.randn(2, FRAMES, 5)

    def moved(frame: int, column: int | None) -> list[bool]:
        """Which frames' predictions change with the context of one frame, or with a column of its conditioning."""

        changed, changed_conditioning = context.clone(), conditioning.clone()
        if column is None:
            changed[:, frame, ..., ::2] += 3
        else:
            changed_conditioning[:, frame, column] += 3
        difference = predictor(changed, None, changed_conditioning) - predictor(context, None, conditioning)
        return (difference.abs().transpose(0, 1).flatten(1).amax(dim=1) > 1e-5).tolist()

    for frame in range(FRAMES):
        for column in (None, *range(5)):
            assert moved(frame, column) == [at >= frame for at in range(FRAMES)], (frame, column)


def test_each_method_builds_the_shipped_predictor_with_the_sizes_of_its_config(tmp_path: pathlib.Path) -> None:
    config = tiny_config("lewm", tmp_path)
    # no two are equal, so a size read from the wrong key shows.
    config["views"]["num_frames"] = 6
    config["model"].update(
        embedding_dimension=26,
        projector_hidden=[31],
        projector_dimension=22,
        predictor_depth=2,
        predictor_num_heads=3,
        predictor_head_dimension=7,
        predictor_mlp_dimension=33,
        predictor_dropout=0.25,
        predictor_output_hidden=35,
        predictor_smoothed_dimension=9,
    )
    model = lewm_train.build_model(config)
    assert isinstance(model.predictor, CausalAdaLNPredictor)
    shapes = {name: tuple(value.shape) for name, value in model.named_parameters()}
    assert shapes["predictor.conditioning_encoder.0.weight"] == (9, 10)  # five actions of two numbers
    assert shapes["predictor.transformer.pos_embedding"] == (1, 5, 22)
    assert shapes["predictor.transformer.layers.1.attn.to_qkv.weight"] == (3 * 3 * 7, 22)
    assert shapes["predictor.transformer.layers.1.mlp.1.weight"] == (33, 22)
    assert shapes["predictor.output_projection.mlp.0.weight"] == (35, 22)
    assert shapes["projector.mlp.0.weight"] == (31, 26)
    assert {module.p for module in model.predictor.transformer.modules() if isinstance(module, nn.Dropout)} == {0.25}
    assert "predictor.transformer.layers.2.attn.to_qkv.weight" not in shapes

    config = tiny_config("vjepa2_ac", tmp_path)
    config["model"].update(predictor_dimension=36, predictor_depth=3, predictor_num_heads=6)
    predictor = train_ac.build(config, CPU)[0].predictor
    assert isinstance(predictor, BlockCausalPredictor)
    assert predictor.action_encoder.weight.shape == predictor.state_encoder.weight.shape == (36, 2)
    assert predictor.output_projection.weight.shape == (config["model"]["embedding_dimension"], 36)
    assert [block.attention.num_heads for block in predictor.blocks] == [6] * 3  # type: ignore[union-attr]


class Halved(CausalAdaLNPredictor):
    """A predictor from outside the package that adds a setting of its own and passes the rest on."""

    def __init__(self, scale: float = 0.5, **settings: Any) -> None:
        super().__init__(**settings)
        self.scale = scale

    def forward(self, *inputs: Any, **named: Any) -> torch.Tensor:
        return self.scale * super().forward(*inputs, **named)


def test_a_predictor_registered_from_outside_is_checked_and_built_like_a_shipped_one(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(components.PREDICTORS, "halved", Halved)
    overrides = [*lewm_overrides(tmp_path), "model.predictor=halved", "model.predictor_depth=2"]

    run_main(monkeypatch, training.main, LEWM_CONFIG, overrides)

    weights = torch.load(tmp_path / "runs/lewm_pusht/ckpt.pt")["model"]
    assert {name.split(".")[3] for name in weights if name.startswith("predictor.transformer.layers.")} == {"0", "1"}
    with pytest.raises(ValueError, match="'halved', which needs model.predictor_num_heads"):
        components.check_predictor({"predictor": "halved", "predictor_depth": 2}, "conditioning")


def test_an_argument_of_a_predictor_registered_from_outside_is_a_setting_that_the_run_saves(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(components.PREDICTORS, "halved", Halved)
    overrides = [*lewm_overrides(tmp_path), "model.predictor=halved"]

    with pytest.raises(SystemExit):
        run_main(monkeypatch, training.main, LEWM_CONFIG, [*overrides, "model.predictor_scal=0.1"])
    assert "error: Unknown config key model.predictor_scal. Keys under model: " in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()

    # LeWM has one token a frame and block_causal reads several, so the setting it lacks must stay refused.
    with pytest.raises(ValueError, match=r"^Unknown config key model\.predictor_dimension\."):
        shipped_config(LEWM_CONFIG, ["model.predictor=block_causal", "model.predictor_dimension=64"])

    copied = shipped_config(LEWM_CONFIG, [*overrides, "model.predictor_scale=2"])
    (tmp_path / "mine.yaml").write_text(yaml.safe_dump(copied, sort_keys=False))
    run_main(monkeypatch, training.main, LEWM_CONFIG, [*overrides, "run.name=default"])
    run_main(monkeypatch, training.main, LEWM_CONFIG, ["model.predictor_scale=2", *overrides, "run.name=typed"])
    run_main(monkeypatch, training.main, str(tmp_path / "mine.yaml"), ["run.name=copied"])

    scales, losses = {}, {}
    for name in ("default", "typed", "copied"):
        path = tmp_path / "runs" / name
        scales[name] = yaml.safe_load((path / "config.yaml").read_text())["model"]["predictor_scale"]
        losses[name] = [record["loss"] for record in read_jsonl(path / "metrics.jsonl") if "loss" in record]
    assert scales == {"default": 0.5, "typed": 2.0, "copied": 2.0}
    assert losses["typed"] == losses["copied"] != losses["default"]


def test_a_lewm_run_without_a_predictor_trains_and_rolls_out_but_refuses_to_plan(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    overrides = [each for each in lewm_overrides(tmp_path) if not each.startswith("model.predictor_")]

    run_main(monkeypatch, training.main, LEWM_CONFIG, [*overrides, "model.predictor=none"])

    run_dir = tmp_path / "runs/lewm_pusht"
    checkpoint = torch.load(run_dir / "ckpt.pt")
    assert not [name for name in checkpoint["model"] if name.startswith("predictor.")]

    run_cli(monkeypatch, eval_cli.main, str(run_dir), "rollout", "windows=4", "--device", "cpu")
    assert (run_dir / "result-rollout.json").is_file()

    def no_work(*args: Any) -> Any:
        raise AssertionError("the model was built")

    monkeypatch.setitem(
        variants.METHODS, "lewm", dataclasses.replace(variants.METHODS["lewm"], load_world_model=no_work)
    )
    out = tmp_path / "planned.lance"
    collecting = ("env=pusht", "policy=planner", f"run={run_dir}", f"out={out}", "episodes=1", "device=cpu")
    for main, arguments in (
        (eval_cli.main, (str(run_dir), "plan", "env=pusht", "--device", "cpu")),
        (collect.main, collecting),
    ):
        with pytest.raises(SystemExit) as exit_info:
            run_cli(monkeypatch, main, *arguments)
        assert exit_info.value.code == 2
        assert "main: error: model.predictor is 'none', which reads no actions" in capsys.readouterr().err
    assert not (run_dir / "result-plan.json").exists() and not out.exists()
