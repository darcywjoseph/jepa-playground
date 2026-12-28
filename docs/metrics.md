# Reading the metrics

This page defines each metric that training and evaluation write, with a caveat for each.

Training logs to `metrics.jsonl`. `eval` writes [result files](reference/result-files.md).

## Losses

The loss keys in `metrics.jsonl` are:

| Key | What it is | Caveat |
| --- | --- | --- |
| `loss` | What the step backpropagates. | An EMA target moves. In `ijepa_cifar10_s0` it rose from 0.14 to 0.22 while `knn_acc` rose from 49% to 67%. |
| `prediction_loss` | `loss` without the penalty. Without a regulariser the two are equal. V-JEPA 2-AC does not log it. | It can start small. `lejepa_imagenette` had 0.075 at step 0 and 0.179 at step 2850. |
| `regularizer_loss` | The unweighted SIGReg or VICReg penalty. VICReg has only its variance and covariance terms. | SIGReg is multiplied by the batch size. |
| `teacher_loss`, `rollout_loss` | The two halves of V-JEPA 2-AC's `loss`. | `teacher_loss` cannot see drift. |
| `mean_target_loss` | The prediction loss of answering the batch's mean target. A predictor that ignores its input ends near it. | Identical targets make it 0. |
| `target_norm` | Mean L2 norm of a target, before normalisation. | It grows with feature scale. |

## Collapse

Training measures these every `logging.diagnostics_every` steps on fixed held-out inputs. No prefix means the features `eval` uses, `context_encoder_` the trained encoder beside an EMA copy, `prediction_` the predictor's output. The keys are:

| Key | What it is | Caveat |
| --- | --- | --- |
| `feature_std`, `feature_std_min` | Mean and smallest standard deviation of the pooled feature dimensions, which VICReg's variance term holds up. | Both grow with feature scale. |
| `rankme` | [RankMe](https://arxiv.org/abs/2210.02885) of the pooled features, not centred. Identical rows give 1. | It counts directions of variation and says nothing of what they encode. |
| `token_rankme` | RankMe of all tokens. | Differences between positions raise it. |
| `target_encoder_distance` | Distance from trained to EMA weights, over the trained weights' norm. | It measures a difference in weights, which need not match the difference in outputs. |

For example, in the three runs below, spread and rank put the last run well above the untrained encoder, while both probes put it below. The last run has `loss.target=stopgrad`, `loss.regularizer=sigreg` and `loss.regularizer_weight=0.05`, without a projector. The first two columns use 384 test images.

| Run | `feature_std` | `rankme` | kNN | Linear |
| --- | --- | --- | --- | --- |
| `ijepa_cifar10_s0` | 0.30 | 85.2 | 67% | 72% |
| `ijepa_cifar10_untrained` | 0.12 | 3.0 | 28% | 38% |
| `ijepa_cifar10_stopgrad_sigreg_s0` | 0.67 | 39.2 | 21% | 31% |

## Gradients

The gradient keys are:

| Key | What it is | Caveat |
| --- | --- | --- |
| `<part>_grad_norm` | L2 norm of a part's gradients, before clipping. | One large layer hides the rest. `logging.diagnostics=full` adds `<part>_block_<i>_grad_norm`. |
| `<term>_<part>_grad_norm` | The same for one weighted loss term, with `full`. | Two large terms can cancel. |

## Probes and actions during training

The keys from probes and action checks during training are:

| Key | What it is | Caveat |
| --- | --- | --- |
| `probe_loss`, `probe_acc` | A linear classifier trained beside the model, scored before each update. | The batch is training data. |
| `knn_acc` | `knn` accuracy every `eval.knn_every` epochs. | Picking checkpoints by it leaks test labels. |
| `true_action_loss`, `shuffled_action_loss` | Prediction loss on held-out windows with their own actions, then another episode's. Equal means the predictor ignores actions. | It uses 24 windows at most. |
| `rollout_mse_h<h>`, `rollout_copy_mse_h<h>` | `mse_h<h>` and `copy_mse_h<h>` below, on those windows. The second needs `full`. | See `rollout`. |

## Evaluation

The keys in the result file of each `eval` task are:

| Task and key | What it is | Caveat |
| --- | --- | --- |
| `knn`: `accuracy` | Vote of the 20 most cosine-similar training features, weighted by exp(similarity / 0.07). | It cannot see feature norms. |
| `linear`: `accuracy`, `val_accuracy`, `lr`, `weight_decay` | The best of 24 linear heads, chosen on 10% of the training rows. | It standardises features, which hides tiny variance. |
| `plan`: `success_rate` | Share of episodes that reach the goal within `eval_budget` steps. | Goals can be easy. On TwoRoom, random plans score 32% (25.9 to 38.8) and the weights that the LeWM authors publish 84% (78.3 to 88.4). Without the starts already at the goal, 24% (18.4 to 30.8) and 82% (75.9 to 87.0). |
| `plan`: `solved_at_start`, `success_rate_unsolved` | Share that start at the goal, and success among the rest. | The rest are fewer episodes. |
| `rollout`: `mse_h<h>`, `copy_mse_h<h>` | Mean squared latent error after `h` predicted steps, and of predicting no change. | Shrinking the latents shrinks both, so compare the ratio. |
| `state_probe`: `r2` | Mean R² of a ridge regression from one frame's latent to each state entry. | One frame shows no velocity. |
| `agreement`: `matched_pearson` | Mean Pearson correlation of each latent dimension of the other run with the dimension of this run matched to it, a different one for each. 1 means the runs agree up to the order, sign and scale of their dimensions. | LeWM's loss is the same for rotated latents, so a low value is expected of two seeds. |
| `agreement`: `procrustes_r2` | R² of the other run's latents from this run's after the best rotation, reflections included, and one scale for all dimensions. | One direction that is stretched in one run and not in the other lowers it. It goes from this run to the other, and the opposite direction can score differently. |
| `agreement`: `linear_r2` | The same after a ridge regression, so 1 means agreement up to a linear map. | It goes from this run to the other, and the opposite direction can score differently. The ridge penalty keeps it a little below 1 even for a run compared with itself. |
| `agreement`: `linear_cka` | [Linear CKA](https://arxiv.org/abs/1905.00414), a similarity from 0 to 1. 1 means agreement up to a rotation and one scale. | Unrelated latents do not score 0. With `D` independent dimensions of equal variance and `N` independent test rows they score about `D`/(`N` + `D`), which for 192 dimensions is 0.09 at 2,000 rows and 0.01 at 20,000. Latents that vary mostly in a few directions score lower. Frames of an episode are alike, which can raise the score of unrelated runs well above `D`/(`N` + `D`). |

The two TwoRoom scores in the `plan` row have 95% intervals in brackets. Both were measured from the same 200 held-out starts in the episodes that the LeWM authors publish, on an Apple M5 (`mps`) at commit `31ccc6b`. Apart from `episodes=200` the settings were the defaults: a goal 25 steps ahead, a budget of 50 steps and `seed=42`. The published weights planned with `cem`, 300 samples and 30 iterations, and the other score used `planner=random`. The paper uses a goal 100 steps ahead, a budget of 150 steps and 10 iterations for TwoRoom, so its score is not comparable. 21 of the 200 starts are at the goal already. The published weights trained on these episodes, so 84% is a score on seen data.

For example, a PushT model trained with `lewm/pusht_LeWM`, and below it the [PushT weights that the authors publish](methods/lewm.md#import-the-published-weights):

| Run | `success_rate` | `mse_h1` | `copy_mse_h1` | `surprise_auc` | `smoothness` |
| --- | --- | --- | --- | --- | --- |
| `lewm_pusht` | 91.5% | 0.004 | 0.157 | 1.00 | 0.91 |
| `lewm_pusht_published` | 87% | 0.007 | 0.167 | 0.99 | 0.90 |

Both success rates are from the same 200 held-out starts on an Apple M5 (`mps`) at commit `c630dab`, with the default `cem` settings above and `seed=42`. Their 95% intervals are 86.8% to 94.6% for `lewm_pusht` and 81.6% to 91.0% for the published weights, and [Scores on PushT](methods/lewm.md#scores-on-pusht) gives their paired difference, 4.5 points with an interval of -0.9 to 10.1. The other four columns are from `rollout` and `analysis` on the M5 at commit `31ccc6b`, with their default settings and `seed=0`. Every figure is from the held-out episodes of the authors' PushT data, in the copy with PNG frames. The published weights trained on those episodes, and `lewm_pusht` did not.

The first three keys of `agreement` go from the strictest kind of agreement to the loosest, so read them together. A low `matched_pearson` beside a high `procrustes_r2` means that two runs found the same latent space with other axes. The matching, the rotation and the regression are fitted on the train episodes and scored on the test episodes, so for unrelated latents `matched_pearson` is about 0 and both R² are about 0 or below. A rotation or a linear map of many dimensions takes many episodes to fit, so a low R² can also mean too few of them. Raise `episodes` to see whether it rises. `linear_cka` fits nothing and uses the test episodes. If the latents of the two runs differ in width, only `linear_r2` and `linear_cka` are reported. V-JEPA 2-AC trains only its predictor, so two of its runs with the same encoder score 1, or just below it for `linear_r2`.

The success rates of `plan` are measured on a limited number of episodes, so they are shown with a 95% interval. It is not in the result file. `results` shows it for `success_rate` and `success_rate_unsolved`, and the viewer shows it for `success_rate`. `eval` prints it after the `success_rate` of the run it evaluates. What the interval covers depends on the number of runs:

- For one run it is a Wilson interval over the episodes planned. 48 successes in 50 episodes give 86.5% to 98.9%. It covers which episodes were drawn, not how much training or the planner's noise varies. `solved_at_start` has none, because it describes the episodes drawn and not the model. A result written before `plan` listed its episodes has no interval until you evaluate the run again.
- For several seeds it is a Student t interval over the rate of each seed, which covers how much training varies. The episodes of different seeds are not pooled.

## Latent analysis

`eval <run> analysis` writes the following keys for the viewer:

| Key | What it is | Caveat |
| --- | --- | --- |
| `r2`, `r2_<name>` | The state probe, and each state entry. | The mean hides entries. `lewm_pusht` has 0.71, but 0.95 for `agent_x` and 0.13 for `agent_vx`. |
| `matched_pearson` | Mean Pearson correlation of each factor of variation with the latent dimension matched to it, a different dimension for each. The page of each environment lists its factors. An angle is one factor, the projection of its sine and cosine that fits the dimension best. The pairs, their signs and the projections are chosen on the train episodes and scored on the test episodes, so unrelated latents score about 0. `matched` in `analysis.json` lists the pairs. | LeWM's loss is the same for rotated latents, so it cannot fix the axes, and a low value is expected. Read it beside the `r2_<name>` of the factors, which stays high when the latents hold a factor spread over many dimensions. For an angle `r2_<name>` reads the plain number, which can differ by whole turns between poses that look the same, so it can be low too. The numbers for LeWM in [Wang and Gao 2026](https://arxiv.org/abs/2612.24874) are not comparable. They match on the frames they score, take absolute correlations and match sine and cosine to separate dimensions. |
| `rollout_r2_h<h>`, `rollout_r2_drop_h<h>` | The probe on latents rolled out `h` steps, and the R² lost. | The first varies with the frames drawn. |
| `surprise_auc` | How often a wrong action costs more than the true one. 0.5 is chance. | It ignores the size of the gap. |
| `distance_alignment` | Spearman correlation of latent and state distance to a goal, over the 25 rows before it. | Angles that wrap around count as far. |
| `linear_dynamics_r2` | Skill of a linear fit of the next latent over the better of copying and the mean. R² uses only the mean. | A low value can mean the dynamics are nonlinear rather than unpredictable. |
| `inverse_dynamics_r2` | R² of the action read linearly from two successive latents. | The action may move nothing visible. |
| `straightness` | Mean cosine between successive steps (Hénaff et al. 2019). | It ignores step length. |
| `smoothness` | 1 minus the mean squared step over twice the variance (after Wiskott and Sejnowski 2002). | A collapsed latent that barely moves scores near 1. |
| `effective_rank`, `top3_variance` | RankMe, and the variance share of three principal components. | Neither sees total variance. |
| `gaussian_distance` | The [SIGReg](https://arxiv.org/abs/2511.08544) statistic of the test frames without its factor of the batch size, averaged over 1,024 random directions. 0 is a standard normal, 0.40 a latent collapsed to 0. | `N` independent rows of a standard normal score about 1.06/`N`, and frames of an episode are alike, so the floor for a run is higher than that. A random direction averages many dimensions and usually looks Gaussian even when single dimensions are not, so a low value does not show that each dimension is Gaussian. A projector's batch norm uses its running statistics here and those of the batch in training, so the latents SIGReg saw differ a little from these. The latent of a method with tokens is their average, which its loss never asked to be Gaussian. |
| `isotropy` | Participation ratio of the covariance over the number of dimensions. 1 is equal variance in every direction. | It does not see total variance. `N` independent rows of `D` dimensions score at most about 1/(1 + `D`/`N`), and frames that are alike score less. |
| `trustworthiness` | Whether frames that are close in the latents are close in the factors of variation too. Each frame's 10 nearest frames in the latents are looked up in the order of its nearest frames in the factors, and each costs the number of places by which it misses the first 10 ([scikit-learn's formula](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.trustworthiness.html)). 1 means that none misses. Each factor is divided by its standard deviation, and an angle counts as its sine and cosine. | Unrelated latents score about 0.5, not 0. It falls when the latents put far states next to each other, but hardly when they pull near states apart. It reads five frames spread over each held-out episode, at most 1,000 with the default `episodes=200`, because with every frame the nearest ones would mostly be the frames just before and after, for any model. Both this score and `continuity` change with the number of episodes read, so compare runs with the same `episodes`. Five frames of one episode are still alike, so latents that only tell the episodes apart score above 0.5. |
| `continuity` | The same with the latents and the factors swapped, so it says whether frames that are close in the factors are close in the latents. | The other caveats are the same, but it falls when the latents pull near states apart, and hardly when they put far states next to each other. Latents that also follow something the factors leave out, such as a goal drawn in the frame, score lower without losing a factor, and `trustworthiness` falls less. |
