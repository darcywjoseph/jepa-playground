# Scene

<img src="../assets/scene.gif" width="240">

Bring a cube, a drawer, a window and the locks of the drawer and the window to a goal state. The arm and its actions are
those of [Cube](cube.md). Each of two buttons turns one lock. The goal is not drawn.

A locked drawer or window hardly moves when the arm pulls it. A press of a button changes what later actions do, and a
plan may have to press before it pulls. The colours of the buttons and handles show what is locked. Success needs all
five parts to be right together.

The scene is from [OGBench](https://github.com/seohongpark/ogbench).

## Specification

| Property | Value |
| --- | --- |
| Action space | [5], each from -1 to 1 |
| Action | A move of the gripper from where it is: along x, y and z (1 is 0.05 m), a turn about the vertical (1 is 0.3 radians), and closing (above 0) or opening (below 0) |
| Observation | [40] |
| State in a collected episode | `observation` [40], `proprio` [19] |
| Factors of variation in a frame | `gripper_x`, `gripper_y`, `gripper_z`, `gripper_closed`, `cube_x`, `cube_y`, `cube_z`, `drawer`, `window` |
| Image | 224 x 224 pixels, RGB |
| Goal | Drawn at each reset |
| Success | The centre of the cube is within 0.04 m of its goal, the drawer and the window are each within the same distance of theirs, and both locks are as in the goal state |
| Longest collected episode | 300 steps, unless you set `max_steps=` |

The entries of `observation` are, in order, `shoulder_pan`, `shoulder_lift`, `elbow`, `wrist_1`, `wrist_2`, `wrist_3`, `shoulder_pan_velocity`, `shoulder_lift_velocity`, `elbow_velocity`, `wrist_1_velocity`, `wrist_2_velocity`, `wrist_3_velocity`, `gripper_x`, `gripper_y`, `gripper_z`, `gripper_yaw_cos`, `gripper_yaw_sin`, `gripper_closed`, `gripper_press`, `cube_x`, `cube_y`, `cube_z`, `cube_quaternion_w`, `cube_quaternion_x`, `cube_quaternion_y`, `cube_quaternion_z`, `cube_yaw_cos`, `cube_yaw_sin`, `drawer_locked`, `drawer_unlocked`, `drawer_button`, `drawer_button_velocity`, `window_locked`, `window_unlocked`, `window_button`, `window_button_velocity`, `drawer`, `drawer_velocity`, `window`, `window_velocity`. Positions and the closing of the gripper are scaled as in the published episodes. They are not in metres.

## Install

```bash
pip install 'jepa-playground[envs,data,mujoco]'
```

Use Python 3.11 or 3.12. dm_control needs labmaze, which has no wheel for Python 3.13.

## Collect episodes

```bash
jepa-playground collect env=scene policy=expert episodes=1000 out=data/scene.lance
```

| Policy | What it does |
| --- | --- |
| `expert` | Sees to the drawer, then the window, then the cube |
| `random` | Draws each action evenly from the action space |
| `planner` | Plans with a world model trained on this environment. Needs `run=`, its run directory |

`noise=` adds Gaussian noise to the actions of any policy. For every setting, read [the `collect` command](../reference/commands.md#collect).

## Speed

Environment steps per second, counted over all copies, on one CPU: Apple M5. Each number is the median of 3 runs at commit `970e3f6`.

| Copies | Without rendering | With an image of each step |
| --- | --- | --- |
| 1 | 2,900 | 205 |
| 16 | 2,640 | 207 |
| 256 | 2,880 | 209 |

Measure it on your machine:

```bash
jepa-playground bench-env scene
```
