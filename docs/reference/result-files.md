# Result files

`jepa-playground eval`, `bench` and `bench-env` each write a JSON file with the schema `jepa.result/v1`. `jepa-playground results` and the viewer read these files.

| Field | Holds |
| --- | --- |
| `schema` | `jepa.result/v1` |
| `kind` | what was measured: `knn`, `linear`, `plan`, `rollout`, `state_probe`, `analysis`, `agreement`, `bench` or `bench-env` |
| `metrics` | the numbers measured |
| `config` | the config of the run, in full |
| `data` | the settings of the evaluation, and the checkpoint it read |
| `meta` | the commit, command line, versions, device and time of the evaluation |
| `episodes` | of a `plan` result only: each episode planned, with its place in the dataset (`episode`), the row it starts from (`step`), whether that start is at the goal already (`solved_at_start`) and whether it succeeded (`success`) |

`eval` writes `result-<kind>.json` into the run directory. A planner other than the default writes `result-plan-<planner>.json`. With `checkpoint=<step>` the file goes to `snapshots/<step>/` in the run directory.

## An example

`result-knn.json` of an I-JEPA run on CIFAR-10:

```json
{
  "schema": "jepa.result/v1",
  "kind": "knn",
  "metrics": {
    "accuracy": 0.6718
  },
  "config": {
    "...": "the run's config, in full"
  },
  "data": {
    "train_size": 50000,
    "test_size": 10000,
    "feature_dimension": 192,
    "num_classes": 10,
    "checkpoint_epoch": 299,
    "checkpoint_step": 58500,
    "k": 20,
    "temperature": 0.07
  },
  "meta": {
    "git_commit": "367cd2abd749d1c61a6fae1db1bb8eca8fbfb9a3",
    "git_dirty": true,
    "argv": [
      "/root/jepa-playground/jepa_playground/eval/__main__.py",
      "runs/ijepa_cifar10_s0",
      "probe=knn,linear"
    ],
    "jepa_playground": "0.1.0",
    "python": "3.12.3",
    "torch": "2.12.1+cu130",
    "platform": "Linux-6.8.0-149-generic-x86_64-with-glibc2.39",
    "device": "cuda",
    "device_name": "NVIDIA RTX PRO 4500 Blackwell",
    "runtime": null,
    "time": "2026-12-09T23:29:47+00:00"
  }
}
```
