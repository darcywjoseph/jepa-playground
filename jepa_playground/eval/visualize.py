"""Images of what a model sees and makes, each a function from tensors to an image, and their logging to a run."""

import math
import pathlib

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from torchvision.utils import make_grid

from jepa_playground import run
from jepa_playground.data import to_pixels
from jepa_playground.encoder import gather_tokens
from jepa_playground.utils.training_utils import eval_mode

SHOWN = 8  # inputs in a logged image
TSNE_POINTS = 5000  # the most points `tsne` lays out
TILE = 192  # side of a drawn chart in pixels, the height the viewer shows media at
GROUND, INK = 0.08, 0.85  # greys of a chart's background and its bars
TARGET = (0.20, 0.55, 0.93)
ERROR = (0.91, 0.40, 0.14)


def patch_mask(idx: torch.Tensor, num_patches: int) -> torch.Tensor:
    """Returns [B, N] bool, true at the patch indices idx [B, K] of each row."""

    return torch.zeros(idx.size(0), num_patches, dtype=torch.bool).scatter_(1, idx.cpu(), True)


def spread(size: int, count: int) -> torch.Tensor:
    """Returns count indices spread evenly from 0 to size - 1, the same on every call."""

    return torch.linspace(0, size - 1, count).round().long()


def _patches(values: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Returns per-patch values [B, N] or [B, N, C] as images [B, C, H, W] of size, each patch one flat square."""

    if values.dim() == 2:
        values = values.unsqueeze(-1)
    side = math.isqrt(values.size(1))
    grid = values.float().unflatten(1, (side, side)).permute(0, 3, 1, 2)
    return F.interpolate(grid, size=size, mode="nearest")


def _principal(rows: torch.Tensor, count: int) -> torch.Tensor:
    """Returns [N, count], the rows [N, D] on their first principal components, the largest first."""

    rows = rows.detach().cpu().double()
    rows = rows - rows.mean(dim=0)
    # eigenvectors of the D by D covariance come in ascending order and the same way on every call.
    vectors = torch.linalg.eigh(rows.T @ rows).eigenvectors
    return (rows @ vectors[:, -count:].flip(1)).float()


def _unit(values: torch.Tensor) -> torch.Tensor:
    """Returns values [N, C] with each column moved to span 0 to 1."""

    low, high = values.min(dim=0).values, values.max(dim=0).values
    return (values - low) / (high - low).clamp_min(1e-8)


def mask_overlay(
    images: torch.Tensor, context: torch.Tensor, target: torch.Tensor, nrow: int = SHOWN // 2
) -> torch.Tensor:
    """Returns one image of the inputs in a grid: context patches as they are, targets tinted, the rest dimmed.

    Args:
        images: [B, 3, H, W] from 0 to 1.
        context: [B, N] bool, the patches the context encoder is given.
        target: [B, N] bool, the patches to predict.
        nrow: inputs in a row of the grid.
    """

    size = (images.size(2), images.size(3))
    shown = images * (0.25 + 0.75 * _patches(context, size))
    tint = torch.tensor(TARGET).view(3, 1, 1).expand_as(shown)
    return make_grid(torch.lerp(shown, tint, 0.6 * _patches(target, size)), nrow=nrow)


def error_overlay(images: torch.Tensor, error: torch.Tensor, nrow: int = SHOWN // 2) -> torch.Tensor:
    """Returns one image of the inputs in dim grey, each predicted patch coloured by its error: brighter is larger.

    Args:
        images: [B, 3, H, W] from 0 to 1.
        error: [B, N], NaN where a patch was not predicted. The largest error of the batch is the brightest.
        nrow: inputs in a row of the grid.
    """

    size = (images.size(2), images.size(3))
    predicted = ~error.isnan()
    largest = error[predicted].max().clamp_min(1e-8) if predicted.any() else 1.0
    level = _patches((error / largest).nan_to_num(0.0), size)
    heat = (0.2 + 0.8 * level) * torch.tensor(ERROR).view(3, 1, 1)
    grey = (0.35 * images.mean(dim=1, keepdim=True)).expand_as(images)
    return make_grid(torch.where(_patches(predicted, size) > 0, heat, grey), nrow=nrow)


def patch_features(images: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """Returns one image: the inputs in a row and under each its patch tokens' first three principal components as RGB.

    Args:
        images: [B, 3, H, W] from 0 to 1.
        tokens: [B, N, D] patch tokens, no class token. The components are those of all B * N tokens together,
            so a colour means the same in every input.
    """

    colours = _unit(_principal(tokens.flatten(0, 1), 3)).unflatten(0, tokens.shape[:2])
    maps = _patches(colours, (images.size(2), images.size(3)))
    return make_grid(torch.cat([images.cpu(), maps]), nrow=images.size(0))


def _scatter(points: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Returns a [3, TILE, TILE] scatter of points [N, 2] on one scale, each class of labels [N] in its own hue."""

    points = points - points.min(dim=0).values
    # the wider component spans the tile and the other keeps its share of it, in the middle.
    points = points / points.max().clamp_min(1e-8)
    points = ((points + (1 - points.max(dim=0).values) / 2) * (TILE - 2)).long()
    classes, which = labels.cpu().unique(return_inverse=True)
    hue = torch.arange(len(classes)) / len(classes)
    # HSV to RGB at saturation 0.75 and value 0.95.
    wheel = ((hue.unsqueeze(1) * 6 + torch.tensor([0.0, 4.0, 2.0])) % 6 - 3).abs().sub(1).clamp(0, 1)
    colours = 0.95 * (0.25 + 0.75 * wheel)
    canvas = torch.full((3, TILE, TILE), GROUND)
    for down in (0, 1):
        for right in (0, 1):
            canvas[:, points[:, 1] + down, points[:, 0] + right] = colours[which].T
    return canvas


def projection(features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Returns a [3, TILE, TILE] scatter of features [N, D] on their first two principal components, on one scale.

    A linear view, so collapse shows as a line or a dot, and classes apart only along curved directions overlap.

    Args:
        labels: [N] class indices; each class gets its own hue.
    """

    return _scatter(_principal(features, 2), labels)


def tsne(features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Returns a [3, TILE, TILE] scatter of features [N, D] laid out by t-SNE, which keeps neighbours together.

    It shows whether classes sit apart. The distance between two groups and a group's size mean nothing, and
    collapsed features still fill the tile, so collapse is read from `projection`.

    Args:
        labels: [N] class indices; each class gets its own hue.
    Raises:
        ImportError: without scikit-learn, which the `tsne` extra installs.
    """

    from sklearn.manifold import TSNE

    # shortcut: thinned evenly past TSNE_POINTS, where t-SNE slows and the tile is full; raise it with a larger tile.
    keep = spread(len(features), min(len(features), TSNE_POINTS))
    rows = features[keep].detach().cpu().float().numpy()
    # starting from the principal components with a fixed seed gives the same layout on every call.
    layout = TSNE(perplexity=min(30.0, (len(rows) - 1) / 3), init="pca", random_state=0).fit_transform(rows)
    return _scatter(torch.from_numpy(layout), labels[keep])


def neighbours(queries: torch.Tensor, found: torch.Tensor, same: torch.Tensor, across: int = 2) -> torch.Tensor:
    """Returns one image of each query followed by its neighbours, `across` queries to a row.

    A query has a light frame. A neighbour's frame is blue if it has the query's class and orange if not.

    Args:
        queries: [Q, 3, H, W] from 0 to 1.
        found: [Q, K, 3, H, W], each query's neighbours, the nearest first.
        same: [Q, K] bool, whether a neighbour has its query's class.
    """

    tiles = torch.cat([queries.unsqueeze(1), found], dim=1).cpu()  # [Q, 1 + K, 3, H, W]
    frames = torch.where(same.cpu().unsqueeze(-1), torch.tensor(TARGET), torch.tensor(ERROR))
    frames = torch.cat([torch.full((len(tiles), 1, 3), INK), frames], dim=1)  # [Q, 1 + K, 3]
    edge = max(1, tiles.size(-1) // 16)
    framed = frames[..., None, None].repeat(1, 1, 1, tiles.size(-2) + 2 * edge, tiles.size(-1) + 2 * edge)
    framed[..., edge:-edge, edge:-edge] = tiles
    return make_grid(framed.flatten(0, 1), nrow=across * tiles.size(1), padding=edge, pad_value=GROUND)


def _bars(heights: torch.Tensor) -> torch.Tensor:
    """Returns [TILE, TILE], heights [K] from 0 to 1 as bars left to right, spread or thinned to fill the width."""

    columns = heights[torch.linspace(0, len(heights) - 1, TILE).round().long()]
    rows = torch.linspace(1, 0, TILE).unsqueeze(1)
    return torch.where(rows < columns, INK, GROUND)


def spectrum(features: torch.Tensor) -> torch.Tensor:
    """Returns a [1, TILE, 2 * TILE + 2] image of two bar charts of features [N, D], which show collapse as it starts.

    Left: the singular values, largest first, on a log scale that ends four decades under the largest. Right: each
    dimension's standard deviation, largest first, from 0 to the largest. Dimensions that die leave the right
    edge of each chart empty. With N under D there are only N singular values, which fill the left chart's width,
    so it shows a rank under N and the right chart shows the rest.
    """

    features = features.detach().cpu().double()
    values = torch.linalg.svdvals(features)
    values = (values / values.max().clamp_min(1e-12)).clamp_min(1e-4).log10() / 4 + 1
    std = features.std(dim=0).sort(descending=True).values
    rule = torch.full((TILE, 2), 0.3)
    return torch.cat([_bars(values.float()), rule, _bars((std / std.max().clamp_min(1e-12)).float())], dim=1)[None]


def log_patch_features(
    path: pathlib.Path, step: int, pictures: torch.Tensor, tokens: torch.Tensor, kind: str = "patch_features"
) -> None:
    """Logs `patch_features` of the first SHOWN pictures [B, 3, H, W] and their patch tokens [B, N, D] to run path."""

    image = patch_features(pictures[:SHOWN], tokens[:SHOWN])
    run.log_image(path, kind, step, image)


def held_out(dataset: Dataset, count: int = SHOWN) -> torch.Tensor:
    """Returns count inputs spread evenly over a dataset of (input, label) pairs, the same ones on every call."""

    return torch.stack([dataset[index][0] for index in spread(len(dataset), count).tolist()])  # type: ignore[arg-type]


@torch.no_grad()
def log_held_out_features(
    path: pathlib.Path, step: int, encoder: nn.Module, inputs: torch.Tensor, pictures: torch.Tensor
) -> None:
    """Logs `patch_features` of inputs the encoder does not train on, as it encodes them now.

    The same inputs at every step, so the images of two steps or of two runs differ only by what was learned.

    Args:
        inputs: [B, 3, H, W] as the encoder takes them, on its device; see `held_out`.
        pictures: the inputs from 0 to 1.
    """

    with eval_mode(encoder):
        tokens = encoder(inputs).float()
    # a class token, if there is one, comes first and belongs to no patch.
    side = math.isqrt(tokens.size(1))
    run.log_image(path, "patch_features", step, patch_features(pictures, tokens[:, -side * side :]))


def log_neighbours(
    path: pathlib.Path,
    step: int,
    train: tuple[torch.Tensor, torch.Tensor],
    test: tuple[torch.Tensor, torch.Tensor],
    train_data: Dataset,
    test_data: Dataset,
    stats: tuple[tuple[float, ...], ...] = (),
    queries: int = 4,
    k: int = 5,
) -> None:
    """Logs `neighbours` of test inputs spread evenly over the split and the k train inputs most like each.

    Likeness is the cosine similarity the kNN probe votes with. Logs nothing for inputs that are not pictures.

    Args:
        train, test: (features [N, D], labels [N]) of each split, in the order of its dataset.
        train_data, test_data: datasets of (input, label); an input is an image [3, H, W] or a clip [3, T, H, W],
            which is drawn as its first frame.
        stats: the (mean, std) the inputs were normalised with; ImageNet's if left out.
    """

    def pictures(dataset: Dataset, indices: torch.Tensor) -> torch.Tensor:
        inputs = torch.stack([dataset[index][0] for index in indices.tolist()])
        return to_pixels(inputs[:, :, 0] if inputs.dim() == 5 else inputs, *stats)

    first = test_data[0][0]
    if first.dim() not in (3, 4) or first.size(0) != 3:
        return
    asked = spread(len(test[0]), min(queries, len(test[0])))
    similarity = F.normalize(test[0][asked].float(), dim=1) @ F.normalize(train[0].float(), dim=1).T
    nearest = similarity.topk(min(k, len(train[0])), dim=1).indices  # [Q, K]
    found = pictures(train_data, nearest.flatten()).unflatten(0, nearest.shape)
    same = train[1][nearest] == test[1][asked].unsqueeze(1)
    run.log_image(path, "neighbours", step, neighbours(pictures(test_data, asked), found, same))


def log_spectrum(path: pathlib.Path, step: int, features: torch.Tensor, kind: str = "spectrum") -> None:
    """Logs `spectrum` of features [N, D] to run path."""

    run.log_image(path, kind, step, spectrum(features))


def log_masked(
    path: pathlib.Path,
    step: int,
    pictures: torch.Tensor,
    context_idx: torch.Tensor,
    target_idxs: list[torch.Tensor],
    tokens: torch.Tensor,
    prediction: torch.Tensor,
    frames: int = 1,
    prefix: str = "",
    patch_features: bool = True,
) -> None:
    """Logs a masked model's training step to run path: masks, prediction error, patch features and the spectrum.

    Args:
        pictures: what to draw on, [S * frames, 3, H, W] from 0 to 1: the first S inputs of the batch, a clip as
            one picture per time step of its tokens.
        context_idx: the batch's visible token indices, [B, K].
        target_idxs: the batch's token indices to predict, one [B, M] per target block.
        tokens: the target encoder's tokens of the batch, [B, N, D], a clip's in order of time.
        prediction: the predictor's output for the batch, every target block stacked, [blocks * B, M, D].
        frames: time steps in an input's tokens; 1 for an image.
        prefix: goes before each kind, e.g. "pretrain/" where steps restart in each phase.
        patch_features: False leaves that image to the caller, who draws it on other inputs.
    """

    shown, num_tokens = len(pictures) // frames, tokens.size(1)
    pictures, tokens, context_idx = pictures.cpu(), tokens.detach().float().cpu(), context_idx[:shown].cpu()
    target_idxs = [idx[:shown].cpu() for idx in target_idxs]
    wanted = F.layer_norm(tokens[:shown], (tokens.size(-1),))
    error = torch.full((shown, num_tokens), torch.nan)
    for made, idx in zip(prediction.detach().float().cpu().chunk(len(target_idxs)), target_idxs, strict=True):
        error.scatter_(1, idx, (made[:shown] - gather_tokens(wanted, idx)).square().mean(dim=-1))

    def by_picture(per_input: torch.Tensor) -> torch.Tensor:
        # [S, frames * G * G, ...] -> [S * frames, G * G, ...], a row for each picture.
        return per_input.unflatten(1, (frames, -1)).flatten(0, 1)

    nrow = frames if frames > 1 else SHOWN // 2
    context = by_picture(patch_mask(context_idx, num_tokens))
    target = by_picture(patch_mask(torch.cat(target_idxs, dim=1), num_tokens))
    run.log_image(path, prefix + "masks", step, mask_overlay(pictures, context, target, nrow))
    run.log_image(path, prefix + "prediction_error", step, error_overlay(pictures, by_picture(error), nrow))
    if patch_features:
        log_patch_features(path, step, pictures, by_picture(tokens[:shown]), prefix + "patch_features")
    log_spectrum(path, step, tokens.mean(dim=1), prefix + "spectrum")
