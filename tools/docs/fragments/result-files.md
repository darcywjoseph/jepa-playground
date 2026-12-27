# Result files

`jepa-playground eval`, `bench` and `bench-env` each write a JSON file with the schema `SCHEMA`. `jepa-playground results` and the viewer read these files.

| Field | Holds |
| --- | --- |
| `schema` | `SCHEMA` |
| `kind` | what was measured: `knn`, `linear`, `plan`, `rollout`, `state_probe`, `analysis`, `bench` or `bench-env` |
| `metrics` | the numbers measured |
| `config` | the config of the run, in full |
| `data` | the settings of the evaluation, and the checkpoint it read |
| `meta` | the commit, command line, versions, device and time of the evaluation |

`eval` writes `result-<kind>.json` into the run directory. A planner other than the default writes `result-plan-<planner>.json`. With `checkpoint=<step>` the file goes to `snapshots/<step>/` in the run directory.
