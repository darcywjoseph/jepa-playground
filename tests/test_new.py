"""The new command: what it copies, what it refuses, and a run of the copy from training to the results table."""

import json
import os
import pathlib
import subprocess
import sys

import pytest

from jepa_playground import cli, config, new
from tests.conftest import TINY_IMAGE_MODEL, as_overrides, read_jsonl

COMMAND = str(pathlib.Path(sys.executable).parent / "jepa-playground")
# the train command, killed as soon as it has saved its first checkpoint.
KILLED_TRAIN = """
import os
from jepa_playground import cli, run
save = run.save_checkpoint
run.save_checkpoint = lambda *args: (save(*args), os._exit(9))
cli.main()
"""


def test_the_copy_trains_resumes_is_probed_and_lands_in_the_results_table(tmp_path: pathlib.Path) -> None:
    def launch(*command: str, exit_code: int = 0) -> str:
        done = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=120)
        assert done.returncode == exit_code, done.stderr
        return done.stdout

    printed = launch(COMMAND, "new", "my_jepa")
    train = ["train", "my_jepa/config.yaml"]
    assert f"  jepa-playground {' '.join(train)}\n  jepa-playground eval runs/my_jepa_fake\n" in printed
    train += as_overrides(
        {
            "runtime": {"device": "cpu"},
            "model": TINY_IMAGE_MODEL,
            "optimization": {"epochs": 2},
            "logging": {"log_every": 1},
        }
    )

    launch(sys.executable, "-c", KILLED_TRAIN, *train, exit_code=9)
    resumed = launch(COMMAND, *train, "run.resume=true")
    launch(COMMAND, "eval", "runs/my_jepa_fake", "--device", "cpu")
    table = launch(COMMAND, "results", "runs/my_jepa_fake")

    assert resumed.startswith("resuming runs/my_jepa_fake/ckpt.pt after epoch 0, at step 4\nepoch 1 step 4 loss")
    assert resumed.endswith("\nsaved runs/my_jepa_fake/ckpt.pt\n")
    records = read_jsonl(tmp_path / "runs/my_jepa_fake/metrics.jsonl")
    assert [record["step"] for record in records if "loss" in record] == list(range(8))
    assert all("rankme" in records[index] for index in (1, -1)), "the collapse diagnostics of the first and last step"
    result = json.loads((tmp_path / "runs/my_jepa_fake/result-knn.json").read_text())
    assert result["config"]["variant"] == "my_jepa.train"
    row = next(line.split() for line in table.splitlines() if "knn" in line)
    assert row[:5] == ["my_jepa_fake", "knn", "accuracy", "1", f"{result['metrics']['accuracy']:.4g}"]


@pytest.mark.parametrize("name", ["my_jepa", "example_fake", "my_example", "fake", "example2"])
def test_the_copy_is_the_shipped_example_with_its_name_changed(
    name: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    new.copy_example(name)

    changed = []
    shipped = [file for file in new.EXAMPLE.iterdir() if file.is_file()]
    assert sorted(file.name for file in shipped) == sorted(file.name for file in (tmp_path / name).iterdir())
    for file in shipped:
        before = file.read_bytes().splitlines(keepends=True)
        after = (tmp_path / name / file.name).read_bytes().splitlines(keepends=True)
        changed += [pair for pair in zip(before, after, strict=True) if pair[0] != pair[1]]
    changes = [(old.split(b"#")[0].strip(), copied.split(b"#")[0].strip()) for old, copied in changed]
    assert sorted(changes) == [
        (
            b"jepa-playground train jepa_playground/example/config.yaml optimization.lr=3e-4",
            f"jepa-playground train {name}/config.yaml optimization.lr=3e-4".encode(),
        ),
        (b"name: example_fake", f"name: {name}_fake".encode()),
        (b"variant: jepa_playground.example.train", f"variant: {name}.train".encode()),
    ]
    assert all(old.partition(b"#")[2] == copied.partition(b"#")[2] for old, copied in changed)


@pytest.mark.parametrize(
    ("name", "error"),
    [
        ("my-jepa", "'my-jepa' cannot name a Python package. Use letters, digits and underscores"),
        ("../mine", "'../mine' cannot name a Python package."),
        ("class", "'class' cannot name a Python package."),
        *((name, f"{name} is a method the toolkit ships.") for name in config.shipped_configs()),
        ("random", "Python already has a module called random."),
        ("taken", "taken already exists in this directory."),
    ],
)
def test_a_name_that_cannot_be_used_is_refused_and_nothing_is_written(
    name: str,
    error: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["jepa-playground"])
    monkeypatch.chdir(tmp_path)
    (tmp_path / "taken").mkdir()

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["new", name])

    assert exit_info.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1].startswith(f"jepa-playground new: error: {error}")
    assert os.listdir(tmp_path) == ["taken"] and not os.listdir(tmp_path / "taken")
