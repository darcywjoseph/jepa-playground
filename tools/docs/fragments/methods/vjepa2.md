V-JEPA 2 has the masks, the loss and the EMA target encoder of [V-JEPA](vjepa.md), and relies on the same copy to avoid
collapse. Its encoder and predictor use rotary position embeddings (RoPE), and it trains in two phases. `pretrain` warms
the learning rate up and then holds it. `cooldown` starts from the weights of `pretrain`, trains on longer clips and
lowers the learning rate to its final value.

One `train` command runs both phases. `pretrain` saves `ckpt-pretrain.pt` and `cooldown` saves `ckpt.pt`, which is the
checkpoint that `eval` and [V-JEPA 2-AC](vjepa2-ac.md) read. Epochs, batch size and `max_steps` are set for each phase,
as in `phases.pretrain.max_steps=100`. To try another cooldown without repeating `pretrain`, start a new run with
`pretrain_checkpoint` set to the first run's `ckpt-pretrain.pt`.

Only the RoPE parts carry their weights to a longer clip. With `model.encoder=vit` or `model.predictor=transformer`,
give both phases the same `num_frames`.

Kinetics-400 is not downloaded for you. The [data guide](../guides/data.md) says which files to fetch and where to put
them.
