"""The image loader on each supported dataset and split, and an I-JEPA run on a dataset other than the default."""

import pathlib
import sys
from collections.abc import Sized
from typing import cast

import pytest
import torch

import jepa_playground
from jepa_playground import run
from jepa_playground.data import images
from jepa_playground.eval import __main__ as eval_cli
from jepa_playground.variants.ijepa import train as ijepa_train
from tests.test_train_smoke import IJEPA_CONFIG, TINY_IMAGE_MODEL, as_overrides, run_main, shipped_config

CLASSES = {"cifar10": 10, "cifar100": 100}
REPO_DATA = pathlib.Path(jepa_playground.__file__).parent.parent / "data"
# where torchvision keeps each dataset under data_dir; a real-data test skips when it is missing, so nothing downloads.
FOLDERS = {"cifar10": "cifar-10-batches-py", "cifar100": "cifar-100-python"}
SIZES = {"train": 50_000, "test": 10_000}


def assert_images(labelled: images.Labelled, name: str) -> None:
    image, label = labelled.dataset[0]
    assert labelled.num_classes == CLASSES[name]
    assert image.shape == (3, 32, 32) and image.dtype == torch.float32
    assert 0 <= label < CLASSES[name]


def test_every_supported_dataset_is_tested() -> None:
    assert set(images.IMAGE_DATASETS) == set(CLASSES) == set(FOLDERS)


@pytest.mark.parametrize("split", images.SPLITS)
@pytest.mark.parametrize("name", CLASSES)
def test_fake_images_take_the_size_and_class_count_of_the_named_dataset(
    name: str, split: str, tmp_path: pathlib.Path
) -> None:
    labelled = images.load_images(name, str(tmp_path / "no-data"), split, fake=True)

    assert_images(labelled, name)
    assert len(cast(Sized, labelled.dataset)) == 512
    assert not (tmp_path / "no-data").exists()


@pytest.mark.parametrize("split", images.SPLITS)
@pytest.mark.parametrize("name", CLASSES)
def test_real_images_have_the_named_datasets_size_and_class_count(name: str, split: str) -> None:
    if not (REPO_DATA / FOLDERS[name]).is_dir():
        pytest.skip(f"{name} is not in {REPO_DATA}")

    labelled = images.load_images(name, str(REPO_DATA), split)

    assert_images(labelled, name)
    assert len(cast(Sized, labelled.dataset)) == SIZES[split]


@pytest.mark.parametrize(("name", "split"), [("imagenet", "train"), ("cifar10", "val")])
def test_an_unknown_dataset_or_split_is_refused_in_one_line(name: str, split: str, tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValueError) as error:
        images.load_images(name, str(tmp_path), split, fake=True)

    assert "\n" not in str(error.value)
    assert str(error.value).endswith(
        "use one of: cifar10, cifar100." if name == "imagenet" else "use one of: train, test."
    )


def test_the_train_cli_refuses_an_unknown_dataset_before_starting_a_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, ijepa_train.main, IJEPA_CONFIG, [f"run.dir={tmp_path}", "data.dataset=imagenet"])

    assert exit_info.value.code == 2
    assert capsys.readouterr().err.endswith(
        "\nmain: error: data.dataset is 'imagenet'; use one of: cifar10, cifar100.\n"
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
    assert checkpoint["probe"]["head"]["weight"].shape == (100, TINY_IMAGE_MODEL["embedding_dimension"])
    monkeypatch.setattr(sys, "argv", ["eval", str(run.run_dir(config)), "probe=knn", "--device", "cpu"])
    eval_cli.main()
    assert capsys.readouterr().out.splitlines()[-1].startswith("knn: accuracy ")
    assert (run.run_dir(config) / "result-knn.json").is_file()
