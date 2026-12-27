# TwoRoom

<img src="../assets/tworoom.gif" width="240">

Move the red agent to a goal position. A wall with one door divides the image into two rooms, and the goal may be in
either. The goal is not drawn. The wall and the door are in the same place in every episode.

When the goal is in the other room, the straight line to it usually ends at the wall, and the way through the door is
longer. A planner minimises a distance in latent space. This environment tests whether that distance takes the wall
into account.

## Specification

| Property | Value |
| --- | --- |
| Action space | [2], each from -1 to 1 |
| Action | The move of the agent along x and y. 1 is 5 pixels |
| Observation | [10]: the agent, the goal and the centres of up to three doors, with zeros for the doors that are not there |
| State in a collected episode | `proprio` [2] |
| Image | 224 x 224 pixels, RGB |
| Goal | Drawn at each reset |
| Success | The agent is within 16 pixels of the goal |
| Longest collected episode | 100 steps, unless you set `max_steps=` |

The entries of `proprio` are, in order, `agent_x`, `agent_y`. Positions are in pixels of the image.

## Install

```bash
pip install 'jepa-playground[envs,data]'
```

## Collect episodes

```bash
jepa-playground collect env=tworoom policy=expert episodes=1000 out=data/tworoom.lance
```

| Policy | What it does |
| --- | --- |
| `expert` | Moves straight at the goal, or at the door while the goal is in the other room |
| `random` | Draws each action evenly from the action space |
| `planner` | Plans with a world model trained on this environment. Needs `run=`, its run directory |

`noise=` adds Gaussian noise to the actions of any policy. For every setting, read [the `collect` command](../reference/commands.md#collect).

## Speed

Environment steps per second, counted over all copies, on one CPU: Apple M5. Each number is the median of 3 runs at commit `970e3f6`.

| Copies | Without rendering | With an image of each step |
| --- | --- | --- |
| 1 | 47,000 | 1,180 |
| 16 | 60,600 | 1,200 |
| 256 | 61,400 | 1,200 |

Measure it on your machine:

```bash
jepa-playground bench-env tworoom
```
