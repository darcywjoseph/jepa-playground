V-JEPA 2-AC makes a world model from a trained [V-JEPA 2](vjepa2.md) encoder. The encoder is frozen and only a predictor
is trained. From the patch tokens, states and actions of the frames so far, it predicts the patch tokens of the next
frame. The loss is the error of predicting each frame of a window from the true frames before it, plus the error of a
short rollout that feeds predictions back in. The targets come from the frozen encoder, so they cannot collapse.

Train V-JEPA 2 first. `encoder_checkpoint` is `runs/vjepa2_kinetics400/ckpt.pt`, where the shipped V-JEPA 2 config
saves, and `train` stops with an error if that file is missing. With `encoder_checkpoint=null` the predictor trains on
a random frozen encoder, which is a baseline and not the method.

The episodes are random actions in the [toy environment](../environments/toy.md), generated as the run reads them, so
there is nothing to download.

Planning needs the `envs` extra. `plan` scores 300 candidate plans for every episode in one batch and keeps every
patch token of each imagined frame, and 50 episodes did not fit in 30 GB on an Apple GPU. The command below plans the
default 200, so add a lower `episodes=` to it.
