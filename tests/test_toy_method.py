"""A method that lives outside the package goes through every shared tool once it is named in VARIANTS."""

import json
import pathlib
import sys
from typing import Any

import pytest
import torch

from jepa_playground import bench, results, run, variants
from jepa_playground.config import load_config
from jepa_playground.eval import __main__ as eval_cli
from jepa_playground.eval import features
from tests.toy_method import train as toy

CONFIG = str(pathlib.Path(toy.__file__).with_name("config.yaml"))


class Crash(Exception):
    pass


def test_a_method_in_its_own_folder_trains_resumes_and_is_benchmarked_probed_and_tabled(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # the one line a new method adds to the package.
    monkeypatch.setitem(variants.VARIANTS, "toy", "tests.toy_method.train")

    def train(name: str, *overrides: str) -> dict[str, Any]:
        monkeypatch.setattr(sys, "argv", ["train", CONFIG, f"run.dir={tmp_path}", f"run.name={name}", *overrides])
        toy.main()
        state: dict[str, Any] = torch.load(tmp_path / name / "ckpt.pt")
        return state

    straight = train("straight")
    save = run.save_checkpoint

    def save_then_crash(*args: Any, **kwargs: Any) -> None:
        save(*args, **kwargs)
        raise Crash

    with monkeypatch.context() as patch, pytest.raises(Crash):
        patch.setattr(run, "save_checkpoint", save_then_crash)
        train("crashed")
    resumed = train("crashed", "run.resume=true")

    assert (resumed["epoch"], resumed["step"]) == (straight["epoch"], straight["step"]) == (1, 16)
    assert all(torch.equal(resumed["model"][key], value) for key, value in straight["model"].items())
    assert (tmp_path / "crashed/metrics.jsonl").read_text() == (tmp_path / "straight/metrics.jsonl").read_text()

    config = load_config(str(tmp_path / "straight/config.yaml"))
    timed = bench.run_bench(config, None, warmup=1, steps=2, data_batches=2)
    assert timed["meta"]["variant"] == "toy" and timed["metrics"]["parameters_trainable"] == 76
    assert timed["metrics"]["data_samples_per_second"] > 0

    test_features, test_labels = features.run_features(tmp_path / "straight", "test")
    assert test_features.shape == (64, 4) and set(test_labels.tolist()) == {0, 1}

    for seed in ("straight", "seed1"):
        if seed == "seed1":
            train(seed, "run.seed=1")
        monkeypatch.setattr(sys, "argv", ["eval", str(tmp_path / seed), "--device", "cpu"])
        eval_cli.main()
        result = json.loads((tmp_path / seed / "result-knn.json").read_text())
        assert result["config"]["variant"] == "toy" and 0 <= result["metrics"]["accuracy"] <= 1

    rows = results.aggregate(results.load_results([tmp_path / "straight", tmp_path / "seed1"]))
    assert {(row["kind"], row["n"]) for row in rows} == {("knn", 2), ("linear", 2)}
    assert "wrote" in capsys.readouterr().out


@pytest.mark.parametrize("weight_decay", [0.0, 0.5])
def test_the_method_decays_its_weights_by_the_configured_weight_decay(
    weight_decay: float, tmp_path: pathlib.Path
) -> None:
    toy.train(load_config(CONFIG, [f"run.dir={tmp_path}", f"optimization.weight_decay={weight_decay}"]))

    decay, no_decay = torch.load(tmp_path / "toy" / "ckpt.pt")["optimizer"]["param_groups"]
    assert (decay["weight_decay"], no_decay["weight_decay"]) == (weight_decay, 0.0)
