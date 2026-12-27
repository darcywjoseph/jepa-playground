# Parts

A part is "for" the methods that take it with their other settings as shipped, and may work for more once those change. One without a "for" works for every method its key names.

`jepa-playground parts` prints this page.

## views.type

```text
views.type, in the config of ijepa, lejepa, lewm, vjepa, vjepa2, vjepa2_ac
  multiblock     I-JEPA's masks: a context block less the target blocks, each a target of its own.
                 for ijepa
  multiblock_3d  V-JEPA's masks: blocks through every frame as one target, the rest as context.
                 for ijepa, vjepa, vjepa2
  augmented      LeJEPA's views: num_views copies of each image, each augmented on its own.
                 for lejepa
  windows        Runs of consecutive frames of an episode, with the conditioning of each.
                 for lewm, vjepa2_ac
  or a class of your own, as module.Class from the directory you run in
  Each has settings of its own, so change it in a config file, not on the command line.
```

## model.encoder

```text
model.encoder, in the config of ijepa, lejepa, lewm, vjepa, vjepa2, vjepa2_ac
  vit       A vision transformer over image or clip patches, with sin-cos or learned positions.
            for ijepa, lejepa, lewm, vjepa, vjepa2_ac; vjepa2 once phases.cooldown.num_frames is 16
  vit_rope  The vision transformer with 3D RoPE in place of sin-cos but not of learned positions.
            for all
```

## model.pool

```text
model.pool, in the config of lejepa, lewm
  class_token  Takes the class token, which the encoder then puts in front of the patch tokens.
  mean         Averages the patch tokens.
```

## model.projector

```text
model.projector, in the config of ijepa, lejepa, lewm, vjepa, vjepa2
  none  Gives the embeddings back as they are.
  mlp   Linear layers with batch norm and an activation between them, applied to each token.
```

## model.projector_activation

```text
model.projector_activation, in the config of ijepa, lejepa, lewm, vjepa, vjepa2
  relu  Applies the rectified linear unit function element-wise.
        for lejepa, lewm; ijepa, vjepa, vjepa2 once model.projector is mlp
  gelu  Applies the Gaussian Error Linear Units function.
        for lejepa, lewm; ijepa, vjepa, vjepa2 once model.projector is mlp
```

## model.predictor

```text
model.predictor, in the config of ijepa, lejepa, lewm, vjepa, vjepa2, vjepa2_ac
  none              Gives the context back as the prediction.
                    for lejepa, lewm
  transformer       A transformer that predicts embeddings at masked positions.
                    for ijepa, vjepa; vjepa2 once phases.cooldown.num_frames is 16
  transformer_rope  The transformer with 3D RoPE, whose weights carry over to another clip length.
                    for ijepa, vjepa, vjepa2
  causal_adaln      LeWM's causal transformer over one vector per frame, conditioned by AdaLN.
                    for lewm
  block_causal      V-JEPA 2-AC's transformer over the patch, action and state tokens of a window.
                    for vjepa2_ac
```

## loss.prediction

```text
loss.prediction, in the config of ijepa, lejepa, lewm, vjepa, vjepa2, vjepa2_ac
  smooth_l1  Smooth L1: quadratic in the difference below 1 and linear above it.
  l1         L1: the absolute difference.
  mse        MSE: the squared difference.
```

## loss.target

```text
loss.target, in the config of ijepa, lejepa, lewm, vjepa, vjepa2
  ema       Encodes the target with an EMA copy of the encoder, without gradient.
            for ijepa, vjepa, vjepa2
  stopgrad  Encodes the target with the encoder itself, without gradient.
            for all
  backprop  Encodes the target with the encoder itself, with gradient.
            for all
```

## loss.target_normalization

```text
loss.target_normalization, in the config of ijepa, lejepa, lewm, vjepa, vjepa2
  layer_norm  Layer norm of each token of the target, without a learned scale or shift.
  none        Leaves the target as it is.
```

## loss.regularizer

```text
loss.regularizer, in the config of ijepa, lejepa, lewm, vjepa, vjepa2
  none    Leaves the regularizer out.
  sigreg  SIGReg: how far the embeddings are from a standard normal along random directions.
  vicreg  VICReg's variance and covariance terms, with the official weights of 25 and 1.
```

## loss.regularizer_input

```text
loss.regularizer_input, in the config of ijepa, lewm, vjepa, vjepa2
  context             Penalises the embeddings the predictor is given.
                      for lewm; ijepa, vjepa, vjepa2 once loss.regularizer is sigreg or vicreg
  context_and_target  Penalises the target's embeddings too.
                      for lewm; ijepa, vjepa, vjepa2 once loss.regularizer is sigreg or vicreg, and
                      loss.target is backprop
```

## planner

```text
planner, a setting of jepa-playground eval <run> plan, for lewm, vjepa2_ac
  cem     Plans by the cross-entropy method.
  icem    Plans by iCEM: CEM with noise smooth in time and the best plans carried over.
  mppi    Plans by MPPI, averaging the best sampled plans by how low their cost is.
  grad    Plans by AdamW on the actions. cost_fn must be differentiable in them.
  random  Draws one plan from a Gaussian around init and never calls cost_fn.
```
