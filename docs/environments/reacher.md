# Reacher

<img src="../assets/reacher.gif" width="240">

Turn the shoulder and the wrist of a two-link arm until both joints are at the angles of a goal pose. The goal is not
drawn.

The motors apply torque, so an action changes how fast the joints turn, and the pose follows over the next steps. One
frame does not show the velocities. A world model has to infer them from several frames.

The arm is the reacher of [dm_control](https://github.com/google-deepmind/dm_control). There the fingertip has to reach
a target. Here that target is not drawn and does not count for success, but the observation still holds the vector to
it.

## Specification

| Property | Value |
| --- | --- |
| Action space | [2], each from -1 to 1 |
| Action | The torque of the shoulder's motor and of the wrist's, as shares of the largest |
| Observation | [6] |
| State in a collected episode | `observation` [6], `proprio` [4] |
| Factors of variation in a frame | `shoulder` (wraps at 2π), `wrist` (wraps at 2π) |
| Image | 224 x 224 pixels, RGB |
| Goal | Drawn at each reset |
| Success | Both joints are within 0.05 radians of the goal pose |
| Longest collected episode | 200 steps, unless you set `max_steps=` |

The entries of `observation` are, in order, `shoulder`, `wrist`, `to_target_x`, `to_target_y`, `shoulder_velocity`, `wrist_velocity`. Angles are in radians.

## Install

```bash
pip install 'jepa-playground[envs,data,mujoco]'
```

Use Python 3.11 or 3.12. dm_control needs labmaze, which has no wheel for Python 3.13.

## Collect episodes

```bash
jepa-playground collect env=reacher policy=random episodes=1000 out=data/reacher.lance
```

| Policy | What it does |
| --- | --- |
| `random` | Draws each action evenly from the action space |
| `planner` | Plans with a world model trained on this environment. Needs `run=`, its run directory |

This environment has no `expert`.

`noise=` adds Gaussian noise to the actions of any policy. For every setting, read [the `collect` command](../reference/commands.md#collect).

## Speed

Environment steps per second, counted over all copies, on one CPU: Apple M5. Each number is the median of 3 runs at commit `970e3f6`.

| Copies | Without rendering | With an image of each step |
| --- | --- | --- |
| 1 | 87,100 | 1,850 |
| 16 | 119,000 | 1,880 |
| 256 | 122,000 | 1,880 |

Measure it on your machine:

```bash
jepa-playground bench-env reacher
```
