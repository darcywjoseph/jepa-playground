# PushT

<img src="../assets/pusht.gif" width="240">

Push the grey T to a goal pose with the round agent, and bring the agent to a goal position of its own. In collected
episodes the green T marks the goal of the grey one. The agent's goal is not drawn.

The T moves only when the agent pushes it, and a push to one side of its centre also turns it. A world model has to
predict contact as well as the agent's own motion. The agent keeps some of its velocity between steps, and one frame
does not show it.

## Specification

| Property | Value |
| --- | --- |
| Action space | [2], each from -1 to 1 |
| Action | The place the agent steers to, relative to where it is. 1 is 100 pixels of a window 512 pixels wide |
| Observation | `proprio` [4], `state` [7] |
| State in a collected episode | `state` [7], `proprio` [4] |
| Factors of variation in a frame | `agent_x`, `agent_y`, `block_x`, `block_y`, `block_angle` (wraps at 2π) |
| Image | 224 x 224 pixels, RGB |
| Goal | The same in every collected episode: `agent_x` 256, `agent_y` 400, `block_x` 256, `block_y` 256, `block_angle` 0.7854, `agent_vx` 0, `agent_vy` 0 |
| Success | `agent_x`, `agent_y`, `block_x` and `block_y`, taken as one vector, are less than 20 pixels of the window from the goal, and `block_angle` is less than 20 degrees from it |
| Longest collected episode | 200 steps, unless you set `max_steps=` |

The entries of `state` are, in order, `agent_x`, `agent_y`, `block_x`, `block_y`, `block_angle`, `agent_vx`, `agent_vy`. Positions are in pixels of the window, not of the image. The angle is in radians.

## Install

```bash
pip install 'jepa-playground[envs,data]'
```

## Collect episodes

```bash
jepa-playground collect env=pusht policy=expert episodes=1000 out=data/pusht.lance
```

| Policy | What it does |
| --- | --- |
| `expert` | Pushes the T face by face to its goal pose, then moves the agent to its own goal |
| `random` | Draws each action evenly from the action space |
| `planner` | Plans with a world model trained on this environment. Needs `run=`, its run directory |

`noise=` adds Gaussian noise to the actions of any policy. For every setting, read [the `collect` command](../reference/commands.md#collect).

## Speed

Environment steps per second, counted over all copies, on one CPU: Apple M5. Each number is the median of 3 runs at commit `7131919`.

| Copies | Without rendering | With an image of each step |
| --- | --- | --- |
| 1 | 27,700 | 1,360 |
| 16 | 32,000 | 1,380 |
| 256 | 32,200 | 1,370 |

Measure it on your machine:

```bash
jepa-playground bench-env pusht
```
