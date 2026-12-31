# Evaluate and compare runs

`jepa-playground eval <run> <task>` evaluates the run's `ckpt.pt` and writes a [result file](../reference/result-files.md) into the run directory. For what each metric means, read [Reading the metrics](../metrics.md).

This page lists the tasks and their settings, then covers planning, evaluating snapshots and comparing runs.

## Tasks

The tasks, and the methods each can evaluate, are:

| Task | Methods | Result file |
| --- | --- | --- |
| `probe=knn,linear` (default) | I-JEPA, LeJEPA, V-JEPA, V-JEPA 2 | `result-knn.json`, `result-linear.json` |
| `plan` | LeWM with a predictor, V-JEPA 2-AC | `result-plan.json` |
| `rollout` | LeWM, V-JEPA 2-AC | `result-rollout.json` |
| `state_probe` | LeWM, V-JEPA 2-AC | `result-state_probe.json` |
| `analysis` | LeWM, V-JEPA 2-AC | `result-analysis.json`, `analysis.json` |
| `agreement` | LeWM, V-JEPA 2-AC | `result-agreement.json` |

Settings follow the task as `key=value`. The main ones and their defaults are:

| Task | Settings |
| --- | --- |
| `knn` | `k=20 temperature=0.07` |
| `linear` | `epochs=100 batch_size=1024 val_fraction=0.1 seed=0` |
| `plan` | `planner=cem episodes=200 horizon=5 receding_horizon=5 goal_offset_steps=25 eval_budget=50 action_prior=dataset batch_tokens=2048 seed=42` |
| `rollout` | `horizon=5 windows=500 seed=0` |
| `state_probe` | `windows=2000 test_fraction=0.2 ridge=1.0 seed=0` |
| `analysis` | `episodes=200 test_fraction=0.2 frames=2000 horizons=1,8,16 windows=500 goal_offset=25 ridge=1.0 seed=0` |
| `agreement` | `other=<run> episodes=200 test_fraction=0.2 ridge=1.0 seed=0` |

The last five tasks use episodes held out of training, so the dataset of a LeWM run must still be at its `data.path`. If that file name does not contain the name of exactly one environment, add `env=` to every task except `rollout` and `agreement`.

`agreement` compares the latents of two runs on the same held-out frames, and `other=` names the second run. For example, to see how alike two seeds of LeWM are:

```bash
jepa-playground eval runs/lewm_pusht_s0 agreement other=runs/lewm_pusht_s1
```

Both runs must hold out the same frames. For LeWM that means the same dataset, `data.split_seed` and `data.test_fraction`.

In a [sweep](configs.md#sweep-a-grid), name a run that is already trained and is not one of the sweep's own, or `results` averages in a run compared with itself.

Note: V-JEPA and V-JEPA 2 can be probed only if they trained with `data.test_fraction` above 0.

## Planning

To evaluate a world model by planning, with the default planner and then with random plans:

```bash
jepa-playground eval runs/lewm_pusht plan
jepa-playground eval runs/lewm_pusht plan planner=random
```

This will print the below:

```text
plan: success_rate 0.935 (95% interval 0.892 to 0.9616), solved_at_start 0.005, success_rate_unsolved 0.9347, wrote runs/lewm_pusht/result-plan.json
plan: success_rate 0.01 (95% interval 0.002747 to 0.03572), solved_at_start 0.005, success_rate_unsolved 0.005025, wrote runs/lewm_pusht/result-plan-random.json
```

The interval after `success_rate` is a 95% Wilson interval. It says how far the rate could move with other episodes, and nothing about a model trained with another seed or another draw of the planner's noise. More episodes narrow it, for example `episodes=500`. The LeWM authors plan 50 episodes. To do the same, set `episodes=50`.

The two lines of output above are from 200 held-out starts of the LeWM authors' PushT data, in the copy with PNG frames, with `seed=42`. They were measured on an Apple M5 (`mps`) with the planning code of commit `79a612e`. One of the 200 starts is at the goal already, which is the `solved_at_start` of 0.005.

`goal_offset_steps` and `eval_budget` count environment steps. `horizon` and `receding_horizon` count model actions, each of which is `data.frameskip` environment steps in LeWM. [The planners](../reference/parts.md#planner) add settings of their own, such as `samples=300 iterations=30 topk=30` for `cem`.

`plan` searches for a group of episodes at a time, so the GPU memory it needs does not grow with `episodes`. `batch_tokens` sizes the group. It is the number of candidate plans imagined at once, times the tokens a frame has in the model, 1 in LeWM and 64 in the shipped V-JEPA 2-AC. Lower it if memory runs out. A group has at least one episode, so if that alone is too much, lower `samples`. The groups change no result, except by rounding.

`planner=grad` needs far more memory than the others, because it keeps the gradients of every candidate in a group. For LeWM on PushT it took about 8.5 GiB on an Apple M5, and `cem` 1.2 GiB. Lower `batch_tokens` for it first, and then `samples`.

Each episode has its own start and random numbers, which depend on `seed` and not on the other episodes. The first 50 episodes of `episodes=200` are those of `episodes=50`.

## Snapshots

Train with `logging.snapshot_every=1` to keep the weights after every epoch. Then evaluate one step, or all of them, with any task except `agreement`:

```bash
jepa-playground eval runs/ijepa_cifar10 checkpoint=195
jepa-playground eval runs/ijepa_cifar10 probe=knn checkpoint=all
jepa-playground results runs/*/snapshots
```

The results go to `snapshots/<step>/` in the run directory, and the table has a row for each snapshot. V-JEPA 2 trains in two phases and counts steps from 0 in each. `phase=` picks one.

## Compare runs

To compare runs, pass their directories to `results`. Here three seeds of I-JEPA are compared with an untrained baseline, the same model stopped after one step with `optimization.max_steps=1`:

```bash
jepa-playground results runs/ijepa_cifar10_s? runs/ijepa_cifar10_untrained
```

This prints a table with a row for each experiment and metric:

```text
max_steps  kind    metric        n  mean       std        low         high
null       knn     accuracy      3  0.6659     0.007199   0.648       0.6838
null       linear  accuracy      3  0.7169     0.005027   0.7044      0.7294
...
1          knn     accuracy      1  0.2776     -          -           -
1          linear  accuracy      1  0.3846     -          -           -
...
```

Runs are averaged if they count as [seeds of one experiment](viewer.md#seeds) and were evaluated after the same epoch with the same settings. If the config sets `max_steps`, they must have the same step instead. `n` counts them, `std` is their sample standard deviation, and `low` and `high` are the ends of a 95% Student t interval of the mean. With few seeds that interval is wide, and for a rate it can pass 100%. Each setting that differs between rows of one method gets a column. Settings of the machine, such as `runtime.device`, are named under the table instead.

A single run has no interval over seeds, so most of its rows show a dash. The `success_rate` and `success_rate_unsolved` of `plan` are the exception. Their `low` and `high` are the Wilson interval over the episodes planned, and a line under the table says what it covers.

## Compare two planning results

Two models evaluated on the same data with the same `seed` plan from the same starts to the same goals. Comparing them episode by episode is a stronger test than asking whether their intervals overlap, because an easy or a hard start counts for both.

To compare them this way, pass the two result files of `plan` to `results --paired`. The planner may differ too. Here one small LeWM, trained for 10 epochs on 600 random episodes of [Toy](../environments/toy.md), is planned with the default planner and with random plans, both with `seed=42` on an Apple M5 (`mps`) and the planning code of commit `cc6d111`:

```bash
jepa-playground results --paired runs/lewm_toy/result-plan.json runs/lewm_toy/result-plan-random.json
```

This prints the success rate of each, how many episodes it solved that the other did not, and the difference:

```text
   result                                 success_rate  solved alone
a  runs/lewm_toy/result-plan.json         0.53          43
b  runs/lewm_toy/result-plan-random.json  0.515         40

a - b: 0.015 (95% interval -0.07413 to 0.1038)
p = 0.8264 (exact McNemar test, 200 episodes)

This compares the two results on these starts, with one draw of the planner's noise, since `seed` sets both.
To compare two recipes, train several seeds of each and read the table that results prints without --paired.
```

The 95% interval is Newcombe's for paired rates. `p` is the chance of a split at least as uneven as 43 against 40 if neither were better. Here it is 0.83, so these 200 episodes give no sign that the default planner beats random plans with this model. That does not show the two are equal, since the interval still allows a difference of 7 points one way and 10 the other.

The two files must have the same starts, `env`, `goal_offset_steps` and `eval_budget`. If they do not, the command says which differ and stops. To get the same starts, plan both with the same `episodes` and `seed`, from runs that hold out the same data. For LeWM that means the same dataset, `data.split_seed` and `data.test_fraction`. For V-JEPA 2-AC it means the same `data.held_out_episodes` and `data.held_out_frames`.

## The viewer

To see the training curves, results, rollouts and latents of runs in a browser, read [The viewer](viewer.md).
