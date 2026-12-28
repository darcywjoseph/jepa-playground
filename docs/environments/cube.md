# Cube

<img src="../assets/cube.gif" width="240">

Pick up a cube with a robot arm and put it down at a goal position on the table. The goal is not drawn, and the cube's
rotation does not count.

The arm fills much of the image. The cube is small and stays still until the gripper touches it. Only the cube counts
for success, so a latent that follows the arm but loses the cube fails. The world model has to predict the grasp,
after which the cube moves with the gripper.

The scene is the single cube of [OGBench](https://github.com/seohongpark/ogbench), in the colours of the published
LeWM episodes.

## Specification

| Property | Value |
| --- | --- |
| Action space | [5], each from -1 to 1 |
| Action | A move of the gripper from where it is: along x, y and z (1 is 0.05 m), a turn about the vertical (1 is 0.3 radians), and closing (above 0) or opening (below 0) |
| Observation | [28] |
| State in a collected episode | `observation` [28], `proprio` [19] |
| Factors of variation in a frame | `gripper_x`, `gripper_y`, `gripper_z`, `gripper_closed`, `cube_x`, `cube_y`, `cube_z` |
| Image | 224 x 224 pixels, RGB |
| Goal | Drawn at each reset |
| Success | The centre of the cube is within 0.04 m of its goal |
| Longest collected episode | 200 steps, unless you set `max_steps=` |

The entries of `observation` are, in order, `shoulder_pan`, `shoulder_lift`, `elbow`, `wrist_1`, `wrist_2`, `wrist_3`, `shoulder_pan_velocity`, `shoulder_lift_velocity`, `elbow_velocity`, `wrist_1_velocity`, `wrist_2_velocity`, `wrist_3_velocity`, `gripper_x`, `gripper_y`, `gripper_z`, `gripper_yaw_cos`, `gripper_yaw_sin`, `gripper_closed`, `gripper_press`, `cube_x`, `cube_y`, `cube_z`, `cube_quaternion_w`, `cube_quaternion_x`, `cube_quaternion_y`, `cube_quaternion_z`, `cube_yaw_cos`, `cube_yaw_sin`. Positions and the closing of the gripper are scaled as in the published episodes. They are not in metres.

## Install

```bash
pip install 'jepa-playground[envs,data,mujoco]'
```

Use Python 3.11 or 3.12. dm_control needs labmaze, which has no wheel for Python 3.13.

## Collect episodes

```bash
jepa-playground collect env=cube policy=expert episodes=1000 out=data/cube.lance
```

| Policy | What it does |
| --- | --- |
| `expert` | Grasps the cube from above, carries it over the goal at a height and lowers it there |
| `random` | Draws each action evenly from the action space |
| `planner` | Plans with a world model trained on this environment. Needs `run=`, its run directory |

`noise=` adds Gaussian noise to the actions of any policy. For every setting, read [the `collect` command](../reference/commands.md#collect).

## Speed

Environment steps per second, counted over all copies, on one CPU: Apple M5. Each number is the median of 3 runs at commit `970e3f6`.

| Copies | Without rendering | With an image of each step |
| --- | --- | --- |
| 1 | 3,940 | 223 |
| 16 | 3,900 | 226 |
| 256 | 4,020 | 226 |

Measure it on your machine:

```bash
jepa-playground bench-env cube
```
