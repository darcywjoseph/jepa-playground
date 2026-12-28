# Toy

<img src="../assets/toy.gif" width="240">

Move the red disc to a goal position. The background is a new set of coloured boxes in each episode. The goal is not
drawn.

The disc moves by the action itself and stops at the edges of the image. There is no velocity, so one frame shows the
whole state. Use this environment to check that a method trains and plans before you move to a slower one.

The config [`vjepa2/toy_VJEPA2_AC`](../methods/vjepa2-ac.md) trains on random-action episodes of this environment, which
it makes itself.

## Specification

| Property | Value |
| --- | --- |
| Action space | [2], each from -0.1 to 0.1 |
| Action | The move of the disc along x and y, as a share of the image's width |
| Observation | [2] |
| State in a collected episode | `state` [2], `proprio` [2] |
| Factors of variation in a frame | `x`, `y` |
| Image | 64 x 64 pixels, RGB |
| Goal | Drawn at each reset |
| Success | The disc is within 0.1 of the image's width of the goal |
| Longest collected episode | 100 steps, unless you set `max_steps=` |

The entries of `state` are, in order, `x`, `y`. Positions are shares of the image's width, from 0 to 1.

## Install

```bash
pip install 'jepa-playground[envs,data]'
```

## Collect episodes

```bash
jepa-playground collect env=toy policy=expert episodes=1000 out=data/toy.lance
```

| Policy | What it does |
| --- | --- |
| `expert` | Moves straight at the goal |
| `random` | Draws each action evenly from the action space |
| `planner` | Plans with a world model trained on this environment. Needs `run=`, its run directory |

`noise=` adds Gaussian noise to the actions of any policy. For every setting, read [the `collect` command](../reference/commands.md#collect).
