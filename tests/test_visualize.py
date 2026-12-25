"""Each image a model's tensors are drawn as, on inputs small enough to check by hand."""

import json
import pathlib

import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset
from torchvision.io import read_image

from jepa_playground import components
from jepa_playground.encoder import gather_tokens
from jepa_playground.eval import visualize
from jepa_playground.variants.vjepa2 import train_ac
from tests.conftest import randomise, shipped_config
from tests.test_bench import tiny_config
from tests.test_projector import METHODS

WHITE = torch.ones(1, 3, 4, 4)


def test_mask_overlay_keeps_context_patches_tints_targets_and_dims_the_rest() -> None:
    context = visualize.patch_mask(torch.tensor([[0]]), 4)
    target = visualize.patch_mask(torch.tensor([[3]]), 4)

    image = visualize.mask_overlay(WHITE, context, target)

    assert image.shape == (3, 4, 4)
    assert image[:, 0, 0].tolist() == [1.0, 1.0, 1.0]
    assert image[:, 0, 3].tolist() == [0.25, 0.25, 0.25]
    tinted = torch.lerp(torch.full((3,), 0.25), torch.tensor(visualize.TARGET), 0.6)
    assert image[:, 3, 3].tolist() == pytest.approx(tinted.tolist())


def test_error_overlay_is_brightest_on_the_worst_patch_and_grey_where_nothing_was_predicted() -> None:
    error = torch.tensor([[float("nan"), 1.0, 4.0, float("nan")]])

    image = visualize.error_overlay(WHITE, error)

    assert image[:, 2, 0].tolist() == pytest.approx(list(visualize.ERROR))
    assert image[0, 0, 2] < image[0, 2, 0]
    assert image[:, 0, 0].tolist() == image[:, 3, 3].tolist() == pytest.approx([0.35] * 3)


def test_patch_features_gives_like_tokens_one_colour_and_unlike_tokens_another() -> None:
    left, right = torch.tensor([1.0, 0.0, 0.0, 0.0]), torch.tensor([0.0, 2.0, 0.0, 0.0])
    tokens = torch.stack([left, right, left, right]).unsqueeze(0)

    image = visualize.patch_features(WHITE, tokens)

    assert image.shape == (3, 14, 8)
    assert bool((image[:, 2:6, 2:6] == 1).all())
    maps = image[:, 8:12, 2:6]
    assert maps[:, 0, 0].tolist() == maps[:, 3, 0].tolist()
    assert maps[:, 0, 0].tolist() != maps[:, 0, 3].tolist()


def test_projection_puts_two_distant_classes_on_opposite_sides_in_two_colours() -> None:
    generator = torch.Generator().manual_seed(0)
    features = 0.1 * torch.randn(40, 5, generator=generator)
    features[20:, 2] += 10
    labels = torch.arange(40) // 20

    image = visualize.projection(features, labels)

    assert image.shape == (3, visualize.TILE, visualize.TILE)
    drawn = (image != visualize.GROUND).any(dim=0)
    colours = {tuple(colour) for colour in image[:, drawn].T.tolist()}
    assert len(colours) == 2
    first = (image == image[:, drawn][:, 0].view(3, 1, 1)).all(dim=0)
    half = visualize.TILE // 2
    assert first[:, :half].any() != first[:, half:].any()


def test_projection_draws_both_components_on_one_scale_so_a_flat_cloud_stays_flat() -> None:
    features = torch.zeros(50, 3)
    features[:, 0] = torch.linspace(-10, 10, 50)
    features[:, 1] = torch.linspace(-1, 1, 50).flip(0) * (torch.arange(50) % 2 * 2 - 1)

    image = visualize.projection(features, torch.zeros(50, dtype=torch.long))

    drawn = (image != visualize.GROUND).any(dim=0)
    rows, columns = drawn.any(dim=1).nonzero(), drawn.any(dim=0).nonzero()
    assert columns.max() - columns.min() > 0.9 * visualize.TILE
    assert rows.max() - rows.min() < 0.2 * visualize.TILE
    assert abs(int(rows.min() + rows.max()) - visualize.TILE) < 8


def test_spectrum_shows_one_bar_for_rank_one_features_and_a_gap_for_a_dead_dimension() -> None:
    rank_one = torch.outer(torch.arange(1.0, 9.0), torch.tensor([1.0, 2.0, 3.0, 0.0]))

    image = visualize.spectrum(rank_one)

    assert image.shape == (1, visualize.TILE, 2 * visualize.TILE + 2)
    singular, std = image[0, -1, : visualize.TILE], image[0, -1, -visualize.TILE :]
    assert singular[0] == visualize.INK and singular[-1] == visualize.GROUND
    assert std[0] == visualize.INK and std[-1] == visualize.GROUND
    assert image[0, 0, 0] == visualize.GROUND


def test_tsne_draws_two_distant_classes_as_two_groups_and_the_same_way_each_time() -> None:
    pytest.importorskip("sklearn")
    generator = torch.Generator().manual_seed(0)
    features = 0.1 * torch.randn(60, 5, generator=generator)
    features[30:, 2] += 10
    labels = torch.arange(60) // 30

    image = visualize.tsne(features, labels)

    assert image.shape == (3, visualize.TILE, visualize.TILE)
    assert torch.equal(image, visualize.tsne(features, labels))
    drawn = (image != visualize.GROUND).any(dim=0)
    first = (image == image[:, drawn][:, 0].view(3, 1, 1)).all(dim=0)
    other = drawn & ~first
    assert any(not (first.any(dim=axis) & other.any(dim=axis)).any() for axis in (0, 1))


def test_neighbours_frames_a_query_light_a_match_blue_and_a_miss_orange() -> None:
    queries = torch.zeros(1, 3, 16, 16)
    found = torch.zeros(1, 2, 3, 16, 16)

    image = visualize.neighbours(queries, found, torch.tensor([[True, False]]))

    assert image.shape == (3, 20, 58)
    corners = [image[:, 1, 1 + 19 * tile].tolist() for tile in range(3)]
    assert corners[0] == pytest.approx([visualize.INK] * 3)
    assert corners[1] == pytest.approx(visualize.TARGET) and corners[2] == pytest.approx(visualize.ERROR)
    assert image[:, 2:18, 2:18].sum() == 0


def test_log_neighbours_puts_the_most_similar_train_inputs_first_and_marks_their_class(
    tmp_path: pathlib.Path,
) -> None:
    train_data = TensorDataset(torch.tensor([0.0, 0.5, 1.0]).view(3, 1, 1, 1).expand(3, 3, 16, 16), torch.arange(3))
    test_data = TensorDataset(torch.full((1, 3, 16, 16), 0.25), torch.tensor([2]))
    train = (torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]), torch.arange(3))
    test = (torch.tensor([[0.0, 2.0]]), torch.tensor([2]))
    plain = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))

    visualize.log_neighbours(tmp_path, 7, train, test, train_data, test_data, plain, k=2)

    record = json.loads((tmp_path / "media.jsonl").read_text())
    assert (record["kind"], record["step"]) == ("neighbours", 7)
    image = read_image(str(tmp_path / record["path"])) / 255
    middles = [image[0, 10, 10 + 19 * tile].item() for tile in range(3)]
    assert middles == pytest.approx([0.25, 1.0, 0.5], abs=0.01)
    assert image[:, 1, 20].tolist() == pytest.approx(visualize.TARGET, abs=0.01)
    assert image[:, 1, 39].tolist() == pytest.approx(visualize.ERROR, abs=0.01)


def test_log_neighbours_logs_nothing_for_inputs_that_are_not_pictures(tmp_path: pathlib.Path) -> None:
    data = TensorDataset(torch.randn(4, 6), torch.zeros(4, dtype=torch.long))
    split = (torch.randn(4, 2), torch.zeros(4, dtype=torch.long))

    visualize.log_neighbours(tmp_path, 0, split, split, data, data)

    assert not (tmp_path / "media.jsonl").exists()


def test_the_prediction_error_is_the_distance_to_the_target_it_is_given(tmp_path: pathlib.Path) -> None:
    target = torch.arange(24.0).view(2, 4, 3)
    prediction = target[:, [1, 3]] + torch.tensor([0.0, 2.0])[None, :, None]

    visualize.log_masked(
        tmp_path,
        0,
        WHITE,
        torch.zeros(2, 1).long(),
        [torch.tensor([[1, 3]] * 2)],
        torch.randn(2, 4, 5),
        target,
        prediction,
    )

    image = read_image(str(tmp_path / "media" / "prediction_error" / "00000000.png")) / 255
    right, wrong = image[:, 0, 3].tolist(), image[:, 3, 3].tolist()
    assert wrong == pytest.approx(visualize.ERROR, abs=0.01)
    assert right == pytest.approx([0.2 * value for value in visualize.ERROR], abs=0.01)


@pytest.mark.parametrize("name", METHODS)
@pytest.mark.parametrize("target", ["ema", "stopgrad", "backprop"])
@pytest.mark.parametrize("projector", ["none", "mlp"])
@pytest.mark.parametrize("normalization", ["layer_norm", "none"])
def test_the_prediction_error_is_drawn_against_the_target_the_loss_used(
    normalization: str, projector: str, target: str, name: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    compared: list[torch.Tensor] = []
    drawn: list[tuple[list[torch.Tensor], torch.Tensor]] = []

    def prediction_loss(prediction: torch.Tensor, wanted: torch.Tensor) -> torch.Tensor:
        compared.append(wanted.detach().clone())
        return nn.functional.mse_loss(prediction, wanted)

    monkeypatch.setitem(components.PREDICTION_LOSSES, "mse", prediction_loss)
    monkeypatch.setattr(visualize, "log_masked", lambda *args, **kwargs: drawn.append((args[4], args[6])))
    chosen = [
        "logging.media_every=1",
        "logging.diagnostics_every=null",  # they call the prediction loss too
        f"loss.target={target}",
        f"loss.target_normalization={normalization}",
        f"model.projector={projector}",
        "model.projector_dimension=20",
    ]
    train, config_path, overrides = METHODS[name]
    train.train(shipped_config(config_path, [*overrides(tmp_path), "loss.prediction=mse", *chosen]))

    # a video method compares once per mask and draws the last.
    masks = 1 if name == "ijepa" else 2
    assert len(drawn) >= 2 and len(compared) == masks * len(drawn)
    for (target_idxs, wanted), used in zip(drawn, compared[masks - 1 :: masks], strict=True):
        torch.testing.assert_close(torch.cat([gather_tokens(wanted, idx) for idx in target_idxs]), used)


def test_the_prediction_error_of_vjepa2_ac_is_the_teacher_forced_loss_of_the_windows_drawn(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn: list[torch.Tensor] = []
    overlay = visualize.error_overlay

    def error_overlay(images: torch.Tensor, error: torch.Tensor, nrow: int) -> torch.Tensor:
        drawn.append(error)
        return overlay(images, error, nrow)

    monkeypatch.setattr(visualize, "error_overlay", error_overlay)
    torch.manual_seed(0)
    config = tiny_config("vjepa2_ac", tmp_path)
    config["data"]["batch_size"] = 3
    model, _, loader = train_ac.build(config, torch.device("cpu"))
    randomise(model.predictor)
    batch = next(iter(loader))
    # large, as an untrained predictor hardly tells the states of nearby frames apart.
    batch = batch._replace(conditioning=10 * torch.randn_like(batch.conditioning))

    train_ac.log_media(tmp_path, 0, model, batch)

    first_two = batch._replace(inputs=batch.inputs[:2], conditioning=batch.conditioning[:2])
    [error] = drawn
    torch.testing.assert_close(error.mean(), train_ac.training_step(model, first_two, 0)["teacher_loss"].detach())


class Patches(nn.Module):
    """Gives a class token and then one token per 2 by 2 patch of an image, with dropout that eval mode turns off."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(12, 5, generator=torch.Generator().manual_seed(0)))
        self.dropout = nn.Dropout(0.5)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        patches = nn.functional.unfold(images, kernel_size=2, stride=2).transpose(1, 2)
        tokens = self.dropout(patches @ self.weight)
        return torch.cat([tokens.mean(dim=1, keepdim=True), tokens], dim=1)


def test_held_out_features_are_drawn_on_the_same_inputs_at_every_step_and_leave_the_encoder_training(
    tmp_path: pathlib.Path,
) -> None:
    generator = torch.Generator().manual_seed(0)
    dataset = TensorDataset(torch.rand(20, 3, 4, 4, generator=generator), torch.zeros(20, dtype=torch.long))
    inputs = visualize.held_out(dataset, 3)
    assert torch.equal(inputs, dataset.tensors[0][[0, 10, 19]])
    encoder = Patches().train()

    visualize.log_held_out_features(tmp_path, 0, encoder, inputs, inputs)
    once = read_image(str(tmp_path / "media" / "patch_features" / "00000000.png"))
    visualize.log_held_out_features(tmp_path, 0, encoder, inputs, inputs)
    again = read_image(str(tmp_path / "media" / "patch_features" / "00000000.png"))
    with torch.no_grad():
        encoder.weight.copy_(torch.randn(12, 5, generator=generator))
    visualize.log_held_out_features(tmp_path, 1, encoder, inputs, inputs)

    first, later = (read_image(str(tmp_path / "media" / "patch_features" / f"{step:08d}.png")) for step in (0, 1))
    assert first.shape[1] == 2 * 4 + 3 * 2
    assert torch.equal(once, again)
    assert torch.equal(first[:, :6], later[:, :6]) and not torch.equal(first[:, 6:], later[:, 6:])
    assert encoder.training and encoder.dropout.training
