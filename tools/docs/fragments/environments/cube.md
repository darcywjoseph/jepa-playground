Pick up a cube with a robot arm and put it down at a goal position on the table. The goal is not drawn, and the cube's
rotation does not count.

The arm fills much of the image. The cube is small and stays still until the gripper touches it. Only the cube counts
for success, so a latent that follows the arm but loses the cube fails. The world model has to predict the grasp,
after which the cube moves with the gripper.

The scene is the single cube of [OGBench](https://github.com/seohongpark/ogbench), in the colours of the published
LeWM episodes.
