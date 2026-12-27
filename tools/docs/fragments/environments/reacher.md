Turn the shoulder and the wrist of a two-link arm until both joints are at the angles of a goal pose. The goal is not
drawn.

The motors apply torque, so an action changes how fast the joints turn, and the pose follows over the next steps. One
frame does not show the velocities. A world model has to infer them from several frames.

The arm is the reacher of [dm_control](https://github.com/google-deepmind/dm_control). There the fingertip has to reach
a target. Here that target is not drawn and does not count for success, but the observation still holds the vector to
it.
