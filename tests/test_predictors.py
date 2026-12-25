"""The predictors that read a conditioning: what reaches them, what they may see, and how the config picks one."""

import pathlib
from typing import Any

import pytest
import torch
from torch import nn

from jepa_playground import components, training
from jepa_playground.encoder import VisionTransformer
from jepa_playground.predictor import BlockCausalPredictor, CausalAdaLNPredictor, NoPredictor, Positions
from jepa_playground.variants.lewm import train as lewm_train
from jepa_playground.variants.lewm.model import LeWM
from jepa_playground.variants.vjepa2 import train_ac
from jepa_playground.variants.vjepa2.model_ac import VJEPA2AC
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

    class_token = True

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return frames[:, :1, :1, 0]


def lewm(predictor: nn.Module, **settings: Any) -> LeWM:
    """LeWM whose latent is a frame's first pixel, without a penalty."""

    return LeWM(FrameValue(), nn.Identity(), predictor, 2, regularizer=None, action_block=1, **settings)


def frames_of(values: list[float]) -> torch.Tensor:
    """One window [1, T, 3, 1, 1] of single-pixel frames."""

    return torch.tensor(values).view(1, -1, 1, 1, 1).expand(-1, -1, 3, -1, -1)


def test_vjepa2_ac_gives_its_predictor_the_action_then_the_state_of_each_frame() -> None:
    recorder = Recorder()
    model = VJEPA2AC(nn.Identity(), recorder, lambda states, actions: states + actions, 2)  # type: ignore[arg-type]
    actions = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    states = torch.tensor([[[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]]])

    train_ac.ac_loss(recorder, torch.randn(1, 3, 4, 6), actions, states, auto_steps=2)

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


def test_lewm_gives_its_predictor_the_normalised_actions_in_order() -> None:
    recorder = Recorder()
    model = lewm(recorder)
    model.action_mean.copy_(torch.tensor([1.0, 10.0]))
    model.action_std.copy_(torch.tensor([2.0, 5.0]))
    actions = torch.tensor([[[3.0, 20.0], [1.0, 5.0], [torch.nan, torch.nan], [9.0, 9.0]]])

    model(frames_of([0.0, 1.0, 2.0, 3.0]), actions)

    # (3 - 1) / 2 and (20 - 10) / 5, then 0 and (5 - 10) / 5. The last frame's action leads out of the window.
    assert recorder.seen == [[[[1.0, 2.0], [0.0, -1.0], [0.0, 0.0]]]]


def test_lewm_without_a_predictor_scores_the_change_between_frames_and_imagines_none() -> None:
    model = lewm(NoPredictor())

    terms = model(frames_of([0.0, 1.0, 3.0, 7.0]), torch.randn(1, 4, 2))
    imagined = model.rollout(torch.tensor([[[5.0], [2.0]]]), torch.randn(1, 3, 4, 2))

    assert terms["loss"].item() == 7.0  # (1 + 4 + 16) / 3
    assert imagined.shape == (1, 3, 4, 1) and (imagined == 2).all()
    assert model.cost(imagined, torch.tensor([[5.0]])).tolist() == [[9.0] * 3]


FRAMES = 4
CONDITIONAL: dict[str, tuple[dict[str, Any], tuple[int, ...]]] = {
    "causal_adaln": (
        {"depth": 2, "num_heads": 3, "head_dimension": 5, "mlp_dimension": 20, "dropout": 0.1, "output_hidden": 7},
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
    with torch.no_grad():
        for parameter in predictor.parameters():  # causal_adaln starts blind to its conditioning
            parameter.add_(0.2 * torch.randn_like(parameter))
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
    config["model"].update(
        history_size=5,
        embedding_dimension=22,
        projector_hidden=31,
        predictor_depth=2,
        predictor_num_heads=3,
        predictor_head_dimension=7,
        predictor_mlp_dimension=33,
        predictor_dropout=0.25,
        predictor_output_hidden=35,
    )
    model = lewm_train.build_model(config)
    assert isinstance(model.predictor, CausalAdaLNPredictor)
    shapes = {name: tuple(value.shape) for name, value in model.named_parameters()}
    assert shapes["predictor.conditioning_encoder.0.weight"] == (10, 10)  # five actions of two numbers
    assert shapes["predictor.transformer.pos_embedding"] == (1, 5, 22)
    assert shapes["predictor.transformer.layers.1.attn.to_qkv.weight"] == (3 * 3 * 7, 22)
    assert shapes["predictor.transformer.layers.1.mlp.1.weight"] == (33, 22)
    assert shapes["predictor.output_projection.mlp.0.weight"] == (35, 22)
    assert shapes["projector.mlp.0.weight"] == (31, 22)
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


def test_the_config_chooses_the_predictor_a_lewm_run_trains(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    overrides = [each for each in lewm_overrides(tmp_path) if not each.startswith("model.predictor_")]

    run_main(monkeypatch, training.main, LEWM_CONFIG, [*overrides, "model.predictor=none"])

    checkpoint = torch.load(tmp_path / "runs/lewm_pusht/ckpt.pt")
    assert not [name for name in checkpoint["model"] if name.startswith("predictor.")]
