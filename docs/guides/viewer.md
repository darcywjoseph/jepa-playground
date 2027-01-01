# The viewer

The viewer is a local web page for analysing runs. Open it via:

```bash
jepa-playground view runs/
```

This serves the run directories in `runs/` and opens a browser. Give it one run directory to open the page of that run. For what each metric means, read [Reading the metrics](../metrics.md).

The viewer has four screens:

| Screen | Question it answers | Needs |
| --- | --- | --- |
| Runs | Is a run collapsing? | a run that has started |
| Compare | Did the swap of one part change the collapse diagnostics? | two or more runs |
| Rollouts | Where does planning fail? | `eval <run> plan` |
| Latent analysis | Does the latent space encode the state? | `eval <run> analysis` |

## Runs

<img src="../assets/viewer-runs.png" alt="The Runs screen with six I-JEPA runs and two LeWM runs">

Each row is a run and each column a metric over training. World models have a table of their own. Point at a chart to read every run of that method at the same step.

The columns are logged by the following:

| Column | Logged by |
| --- | --- |
| Feature std, RankMe | training, every `logging.diagnostics_every` steps |
| Online probe | training with `eval.online_probe=true` |
| kNN accuracy | training with `eval.knn_every=1` |
| State probe R², Planning success | `eval <run> state_probe` and `eval <run> plan` |

### One run

<img src="../assets/viewer-run.png" alt="The page of one I-JEPA run, with a chart for each metric it logged">

Click a run's name for a chart of every metric it logged. Find the step where a collapse began, then read the losses and gradient norms at that step. The results, the commit and the whole config are below the charts.

[The images a run logs](../analysis.md#images), such as masks and patch features, are there too.

If you evaluated [snapshots](evaluate.md#snapshots), this page and Compare chart those results by step.

## Compare

<img src="../assets/viewer-compare-seeds.png" alt="The Compare screen with two I-JEPA experiments, each the mean of three seeds">

Click a column heading to enlarge that metric. Untick a run to leave it out.

"Config differences" lists every key that differs between the experiments shown. Check that it holds only the part you swapped. "Results" gives the mean and 95% interval of each evaluation. Here the second experiment ends with a far higher RankMe, but the intervals of both probes overlap, so these runs do not show that the swap helps.

### Seeds

Runs count as seeds of one experiment if their configs differ only in the `run` section, `logging.log_every`, `logging.diagnostics_every`, `logging.diagnostics`, `logging.media_every`, `logging.snapshot_every`, `eval.knn_every`, `data.num_workers` and, for CIFAR and Imagenette, `data.data_dir`. Compare draws their mean with a band of one standard deviation. Untick "Average seeds" to see each run. On the Runs screen, click "Average seeds" to combine them.

## Rollouts

<img src="../assets/viewer-rollouts.png" alt="The Rollouts screen with a failed TwoRoom episode open beside its goal">

This replays the last `plan` evaluation of a world model, failed episodes first. Click an episode to see its goal, its latent distance to the goal at each step, and the planner's cost at each iteration. If the latent distance falls while the agent stays far from its goal, suspect the latent space. If it never falls, suspect the predictor or the planner. In the episode shown, the distance halves while the wall still blocks the way.

## Latent analysis

<img src="../assets/viewer-latents.png" alt="The Latent analysis screen with the true state beside the latents of two LeWM runs">

The first panel holds the true states of held-out frames. The others hold the states that a linear map reads from each model's latents. If a model encodes the state, its panel looks like the first. Of the two shown, only the one trained with SIGReg does. Choose the state entries to use as axes, or switch to principal components. "Compare with" adds up to five models analysed on the same environment. The spectra and a table of metrics are below.

## Follow a run while it trains

Leave the viewer open. The page of a run updates every second, and Runs and Compare every five. Rollouts follows a `plan` evaluation as it runs. An unfinished run that has logged nothing for five minutes is marked stale.

## Address and port

The viewer listens on `127.0.0.1:8642`, which only your machine can reach. `--port` changes the port, and `--no-browser` leaves the browser closed. `--host 0.0.0.0` lets other machines connect.

Note: there is no password, so anyone who can reach the port can see your runs.
