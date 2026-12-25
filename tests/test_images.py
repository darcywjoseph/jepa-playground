"""The image loader on each dataset and split, the augmentations a config lists, and runs on other datasets."""

import logging
import pathlib
import re
import shutil
import sys
from collections.abc import Sized
from typing import Any, cast

import pytest
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import v2

import jepa_playground
from jepa_playground import run, training
from jepa_playground.data import SPLITS, Labelled, images
from jepa_playground.eval import __main__ as eval_cli
from jepa_playground.variants.ijepa import train as ijepa_train
from jepa_playground.variants.lejepa import train as lejepa_train
from tests.conftest import IJEPA_CONFIG, TINY_IMAGE_MODEL, as_overrides, read_jsonl, shipped_config
from tests.test_train_smoke import (
    LEJEPA_CONFIG,
    LEJEPA_IMAGENETTE_CONFIG,
    TINY_LEJEPA_MODEL,
    VJEPA2_CONFIG,
    VJEPA_CONFIG,
    run_main,
)

CLASSES = {"cifar10": 10, "cifar100": 100}
REPO_DATA = pathlib.Path(jepa_playground.__file__).parent.parent / "data"
# where torchvision keeps each dataset under data_dir; a real-data test skips when it is missing, so nothing downloads.
FOLDERS = {"cifar10": "cifar-10-batches-py", "cifar100": "cifar-100-python"}
SIZES = {"train": 50_000, "test": 10_000}


def assert_images(labelled: Labelled, name: str) -> None:
    image, label = labelled.dataset[0]
    assert labelled.num_classes == CLASSES[name]
    assert image.shape == (3, 32, 32) and image.dtype == torch.float32
    assert 0 <= label < CLASSES[name]


def test_every_supported_dataset_is_tested() -> None:
    assert set(images.IMAGE_DATASETS) == set(CLASSES) | {"imagenette", "folder"}
    assert set(CLASSES) == set(FOLDERS)


@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("name", CLASSES)
def test_fake_images_take_the_size_and_class_count_of_the_named_dataset(
    name: str, split: str, tmp_path: pathlib.Path
) -> None:
    labelled = images.load_images(name, str(tmp_path / "no-data"), split, fake=True)

    assert_images(labelled, name)
    assert len(cast(Sized, labelled.dataset)) == 512
    assert not (tmp_path / "no-data").exists()


@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("name", CLASSES)
def test_real_images_have_the_named_datasets_size_and_class_count(name: str, split: str) -> None:
    if not (REPO_DATA / FOLDERS[name]).is_dir():
        pytest.skip(f"{name} is not in {REPO_DATA}")

    labelled = images.load_images(name, str(REPO_DATA), split)

    assert_images(labelled, name)
    assert len(cast(Sized, labelled.dataset)) == SIZES[split]


def test_load_split_reads_the_configs_dataset_at_its_size_without_augmentation(tmp_path: pathlib.Path) -> None:
    overrides = ["data.dataset=cifar100", "data.fake_data=true", "model.image_size=48", f"data.data_dir={tmp_path}"]
    config = shipped_config(IJEPA_CONFIG, overrides)

    labelled = images.load_split(config, "test")

    expected = images.load_images("cifar100", str(tmp_path), "test", 48, fake=True)
    assert labelled.num_classes == 100
    assert torch.equal(labelled.dataset[3][0], expected.dataset[3][0])


@pytest.mark.parametrize(("name", "split"), [("imagenet", "train"), ("cifar10", "val")])
def test_an_unknown_dataset_or_split_is_refused_in_one_line(name: str, split: str, tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValueError) as error:
        images.load_images(name, str(tmp_path), split, fake=True)

    assert "\n" not in str(error.value)
    assert str(error.value).endswith(
        "use one of: cifar10, cifar100, imagenette, folder." if name == "imagenet" else "use one of: train, test."
    )


def test_the_train_cli_refuses_an_unknown_dataset_before_starting_a_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, training.main, IJEPA_CONFIG, [f"run.dir={tmp_path}", "data.dataset=imagenet"])

    assert exit_info.value.code == 2
    assert capsys.readouterr().err.endswith(
        "\nmain: error: data.dataset is 'imagenet'; use one of: cifar10, cifar100, imagenette, folder.\n"
    )
    assert not any(tmp_path.iterdir())


def test_a_cifar100_run_trains_a_100_class_probe_and_evaluates(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = shipped_config(
        IJEPA_CONFIG,
        as_overrides(
            {
                "runtime": {"device": "cpu"},
                "data": {
                    "dataset": "cifar100",
                    "data_dir": str(tmp_path / "no-data"),
                    "batch_size": 128,
                    "num_workers": 0,
                    "fake_data": True,
                },
                "model": TINY_IMAGE_MODEL,
                "optimization": {"max_steps": 1},
                "eval": {"online_probe": True},
                "run": {"dir": str(tmp_path / "runs")},
            }
        ),
    )

    ijepa_train.train(config)

    checkpoint = torch.load(run.run_dir(config) / "ckpt.pt")
    assert checkpoint["probe"]["head"]["1.weight"].shape == (100, TINY_IMAGE_MODEL["embedding_dimension"])
    monkeypatch.setattr(sys, "argv", ["eval", str(run.run_dir(config)), "probe=knn", "--device", "cpu"])
    eval_cli.main()
    assert capsys.readouterr().out.splitlines()[-1].startswith("knn: accuracy ")
    assert (run.run_dir(config) / "result-knn.json").is_file()


def image_folder(root: pathlib.Path, splits: tuple[str, ...], classes: int = 3, per_class: int = 4) -> pathlib.Path:
    """Writes per_class images of differing sizes for each class under each split of root."""

    for split in splits:
        for label in range(classes):
            (root / split / f"class{label}").mkdir(parents=True)
            for index in range(per_class):
                size = (20 + 7 * index, 31 - 3 * index)
                Image.new("RGB", size, (80 * label, 10 * index, 0)).save(
                    root / split / f"class{label}" / f"{index}.png"
                )
    return root


@pytest.mark.parametrize("test_folder", ["test", "val"])
def test_a_folder_of_images_of_any_size_loads_at_the_asked_size_with_its_classes_counted(
    test_folder: str, tmp_path: pathlib.Path
) -> None:
    root = image_folder(tmp_path / "mine", ("train", test_folder))

    train = images.load_images("folder", str(root), "train", image_size=16)
    test = images.load_images("folder", str(root), "test", image_size=16)

    assert (train.num_classes, test.num_classes) == (3, 3)
    assert len(cast(Sized, train.dataset)) == len(cast(Sized, test.dataset)) == 12
    assert {train.dataset[index][0].shape for index in range(12)} == {(3, 16, 16)}
    assert [train.dataset[index][1] for index in (0, 4, 8)] == [0, 1, 2]


@pytest.mark.parametrize(("split", "size"), [("train", 12), ("test", 9)])
def test_load_split_reads_the_split_it_is_asked_for(split: str, size: int, tmp_path: pathlib.Path) -> None:
    root = image_folder(tmp_path / "mine", ("train",))
    image_folder(root, ("test",), per_class=3)
    config = shipped_config(IJEPA_CONFIG, ["data.dataset=folder", f"data.data_dir={root}"])

    assert len(cast(Sized, images.load_split(config, split).dataset)) == size


def test_a_test_folder_missing_a_class_keeps_the_labels_of_the_train_folder(tmp_path: pathlib.Path) -> None:
    root = image_folder(tmp_path / "mine", ("train", "test"))
    shutil.rmtree(root / "test" / "class1")

    test = images.load_images("folder", str(root), "test", image_size=16)

    assert test.num_classes == 3
    assert [test.dataset[index][1] for index in range(8)] == [0] * 4 + [2] * 4


def test_a_test_folder_with_a_class_the_train_folder_lacks_is_refused(tmp_path: pathlib.Path) -> None:
    root = image_folder(tmp_path / "mine", ("train", "test"))
    shutil.rmtree(root / "train" / "class1")

    with pytest.raises(ValueError, match="class1"):
        images.load_images("folder", str(root), "test", image_size=16)


def test_a_folder_without_the_split_and_a_varied_dataset_without_a_size_are_refused(tmp_path: pathlib.Path) -> None:
    root = image_folder(tmp_path / "mine", ("train",))

    with pytest.raises(ValueError, match="has no test or val folder"):
        images.load_images("folder", str(root), "test", image_size=16)
    with pytest.raises(ValueError, match="vary in size, so image_size must be given"):
        images.load_images("folder", str(root), "train")


def test_cifar_can_be_loaded_at_another_size(tmp_path: pathlib.Path) -> None:
    labelled = images.load_images("cifar10", str(tmp_path), "test", image_size=48, fake=True)

    assert labelled.dataset[0][0].shape == (3, 48, 48)


def test_augmentations_are_built_in_the_order_listed_with_p_as_each_ones_chance() -> None:
    built = images.build_augmentations(
        {
            "gaussian_blur": {"kernel_size": 3, "sigma": [0.1, 2.0], "p": 0.25},
            "random_resized_crop": {"scale": [0.5, 1.0]},
            "random_grayscale": {"p": 0.75},
            "color_jitter": {"brightness": 0.4},
        },
        image_size=24,
    )

    blur, crop, grayscale, jitter = built
    assert isinstance(blur, transforms.RandomApply) and blur.p == 0.25
    assert isinstance(blur.transforms[0], transforms.GaussianBlur)
    assert isinstance(crop, transforms.RandomResizedCrop) and crop.size == (24, 24) and list(crop.scale) == [0.5, 1.0]
    assert isinstance(grayscale, transforms.RandomGrayscale) and grayscale.p == 0.75
    assert isinstance(jitter, transforms.ColorJitter)
    assert transforms.Compose(built)(Image.new("RGB", (40, 30))).size == (24, 24)


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (
            {"mixup": {}},
            r"^data\.augmentations has 'mixup'; use only: random_resized_crop, .*random_horizontal_flip\.$",
        ),
        ({"random_grayscale": {"chance": 0.2}}, r"^data\.augmentations\.random_grayscale is \{'chance': 0\.2\}: "),
    ],
)
def test_an_unknown_augmentation_or_argument_is_refused_in_one_line(spec: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message) as error:
        images.build_augmentations(spec, image_size=24)

    assert "\n" not in str(error.value)


def test_the_train_cli_refuses_an_unknown_augmentation_argument_before_starting_a_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    overrides = [f"run.dir={tmp_path}", "data.augmentations.gaussian_blur.kernel_size=4"]

    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, training.main, LEJEPA_CONFIG, overrides)

    assert exit_info.value.code == 2
    assert "data.augmentations.gaussian_blur is " in capsys.readouterr().err
    assert not any(tmp_path.iterdir())


def test_an_override_changes_one_augmentation_of_the_shipped_config() -> None:
    config = shipped_config(LEJEPA_CONFIG, ["data.augmentations.gaussian_blur.p=0.0"])

    built = images.build_augmentations(config["data"]["augmentations"], config["model"]["image_size"])

    assert [type(transform).__name__ for transform in built] == [
        "RandomResizedCrop",
        "RandomApply",
        "RandomGrayscale",
        "RandomApply",
        "RandomSolarize",
        "RandomHorizontalFlip",
    ]
    assert cast(transforms.RandomApply, built[3]).p == 0.0


def test_lejepa_trains_and_evaluates_on_a_folder_of_images_with_the_imagenette_config(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    root = image_folder(tmp_path / "mine", ("train", "val"), classes=3, per_class=8)
    config = shipped_config(
        LEJEPA_IMAGENETTE_CONFIG,
        as_overrides(
            {
                "runtime": {"device": "cpu"},
                "data": {"dataset": "folder", "data_dir": str(root), "batch_size": 8, "num_workers": 0},
                "model": {**TINY_LEJEPA_MODEL, "image_size": 32},
                "optimization": {"epochs": 1},
                "eval": {"online_probe": True, "knn_every": 1},
                "run": {"dir": str(tmp_path / "runs")},
                "logging": {"log_every": 1, "media_every": 2},
            }
        ),
    )
    caplog.set_level(logging.INFO)

    lejepa_train.train(config)

    checkpoint = torch.load(run.run_dir(config) / "ckpt.pt")
    assert checkpoint["step"] == 3 and checkpoint["probe"]["head"]["1.weight"].shape[0] == 3
    assert re.search(r"^epoch 0 knn_acc \S+$", "\n".join(caplog.messages), re.MULTILINE)
    monkeypatch.setattr(sys, "argv", ["eval", str(run.run_dir(config)), "probe=knn", "--device", "cpu"])
    eval_cli.main()
    assert (run.run_dir(config) / "result-knn.json").is_file()
    media = read_jsonl(run.run_dir(config) / "media.jsonl")
    assert [(record["step"], record["kind"]) for record in media] == [
        (0, "patch_features"),
        (0, "spectrum"),
        (2, "patch_features"),
        (2, "spectrum"),
        (3, "projection"),
        (3, "tsne"),
        (3, "neighbours"),
        (3, "test_spectrum"),
    ]
    assert all((run.run_dir(config) / record["path"]).is_file() for record in media)

    root.rename(tmp_path / "moved")
    (run.run_dir(config) / "result-knn.json").unlink()
    caplog.clear()
    tsne = run.media_file(run.run_dir(config), "tsne", 3)
    drawn_at = tsne.stat().st_mtime_ns
    eval_cli.main()
    assert (run.run_dir(config) / "result-knn.json").is_file()
    assert tsne.stat().st_mtime_ns == drawn_at  # slow to draw, so the checkpoint's image is kept
    index = run.run_dir(config) / "media.jsonl"
    index.write_text("".join(line for line in index.read_text().splitlines(keepends=True) if "tsne" not in line))
    eval_cli.main()
    assert "media/tsne/" in index.read_text()  # an image without its index line is drawn again
    assert not [record for record in caplog.records if record.levelno == logging.WARNING]
    run.media_file(run.run_dir(config), "neighbours", 3).unlink()
    eval_cli.main()
    assert any(
        record.levelno == logging.WARNING and record.getMessage().startswith("no neighbours image, the run's data")
        for record in caplog.records
    )


@pytest.mark.parametrize(("split", "size"), [("train", 9469), ("test", 3925)])
def test_real_imagenette_loads_at_the_asked_size(split: str, size: int) -> None:
    if not (REPO_DATA / "imagenette2-160").is_dir():
        pytest.skip(f"imagenette is not in {REPO_DATA}")

    labelled = images.load_images("imagenette", str(REPO_DATA), split, image_size=128)

    assert labelled.num_classes == 10 and len(cast(Sized, labelled.dataset)) == size
    assert labelled.dataset[0][0].shape == (3, 128, 128)


def test_augmentations_from_the_v2_library_treat_a_clip_as_one_image() -> None:
    spec: dict[str, dict[str, Any]] = {
        "random_resized_crop": {"scale": [0.3, 1.0]},
        "color_jitter": {"brightness": 0.4, "p": 1.0},
    }

    built = images.build_augmentations(spec, image_size=8, library=v2)
    clip = v2.Compose(built)(torch.randint(0, 255, (1, 3, 16, 16), dtype=torch.uint8).repeat(5, 1, 1, 1))

    assert isinstance(built[0], v2.RandomResizedCrop) and isinstance(built[1], v2.RandomApply)
    # every frame held the same picture and got the same crop and jitter.
    assert clip.shape == (5, 3, 8, 8) and all(torch.equal(frame, clip[0]) for frame in clip)


@pytest.mark.parametrize("config_path", [VJEPA_CONFIG, VJEPA2_CONFIG])
def test_the_video_configs_list_their_crop_and_flip(config_path: str) -> None:
    config = shipped_config(config_path, ["data.augmentations.random_horizontal_flip.p=0.0"])

    crop, flip = images.build_augmentations(config["data"]["augmentations"], config["model"]["image_size"], v2)

    assert isinstance(crop, v2.RandomResizedCrop) and list(crop.ratio) == [0.75, 1.35]
    assert isinstance(flip, v2.RandomHorizontalFlip) and flip.p == 0.0
