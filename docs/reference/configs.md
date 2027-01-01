# Shipped configs

`jepa-playground config <name>` prints any of these, to copy and change.

## ijepa/cifar10_IJEPA

```yaml
# I-JEPA on CIFAR-10; data.dataset=cifar100 trains on CIFAR-100 instead.

variant: ijepa # picks the train module in jepa_playground.variants

runtime:
  device: auto # auto | cuda | mps | cpu
  amp: none # none | bf16 (mixed precision on CUDA and MPS)
  compile: false # torch.compile the encoders and predictor

run:
  name: ijepa_cifar10 # the run directory is <dir>/<name>
  dir: runs
  seed: 0
  resume: false # true = continue the run in <dir>/<name> from its last checkpoint

data:
  dataset: cifar10 # cifar10 | cifar100 | imagenette | folder (<data_dir>/train/<class>/ and test/<class>/)
  data_dir: data
  batch_size: 256
  augmentations: # applied in this order to each training image; keys of AUGMENTATIONS in jepa_playground.data.images
    random_resized_crop: {scale: [0.3, 1.0]}
  num_workers: 4
  fake_data: false

views:
  type: multiblock # a key of VIEWS in jepa_playground.views
  num_target_blocks: 4
  target_scale: [0.15, 0.2]
  target_aspect_ratio: [0.75, 1.5]
  context_scale: [0.85, 1.0]
  min_keep: 4

model:
  encoder: vit # a key of ENCODERS in jepa_playground.components
  projector: none # none | mlp (its output is what is predicted, compared and regularised; evaluation reads the encoder)
  predictor: transformer # a key of PREDICTORS
  image_size: 32
  patch_size: 4
  embedding_dimension: 192
  depth: 6
  num_heads: 3
  projector_hidden: [2048] # width of each hidden layer, any number of them
  projector_activation: gelu # gelu | relu
  projector_dimension: 192
  predictor_dimension: 96
  predictor_depth: 4
  predictor_num_heads: 3

loss:
  prediction: smooth_l1 # smooth_l1 (official code) | mse (the paper) | l1
  target: ema # ema | stopgrad (same encoder, no gradient) | backprop (same encoder, with gradient)
  target_normalization: layer_norm # layer_norm (each target token to mean 0 and spread 1) | none
  regularizer: none # none | sigreg | vicreg (a penalty on the embeddings against collapse)
  regularizer_input: context # context | context_and_target (also the whole image, which needs target: backprop)
  regularizer_weight: 0.005
  sigreg_num_slices: 256 # random directions SIGReg tests along

optimization:
  epochs: 300
  warmup_fraction: 0.05
  start_lr: 1.0e-4
  lr: 1.0e-3
  final_lr: 1.0e-6
  weight_decay: 0.04
  final_weight_decay: 0.4
  ema: [0.996, 1.0] # momentum at the first and last step; only used by loss.target=ema
  max_steps: null

logging:
  log_every: 50
  diagnostics_every: 100 # log collapse, gradient and target diagnostics every this many steps and at the last, null for never
  diagnostics: basic # basic | full (also gradient norms by block and by loss term, and images of the spectra behind rankme; adds 0.1% to training time, 0.7% with a regularizer)
  media_every: null # log images of the masks, prediction error and features for the viewer every this many steps
  snapshot_every: null # save the weights under snapshots/ every this many epochs and at the last, null for never

eval: # watch the encoder while it trains
  online_probe: false
  probe_lr: 1.0e-3
  knn_every: null
```

## lejepa/cifar10_LeJEPA

```yaml
# LeJEPA on CIFAR-10; data.dataset=cifar100 trains on CIFAR-100 instead.

variant: lejepa # picks the train module in jepa_playground.variants

runtime:
  device: auto # auto | cuda | mps | cpu
  amp: none # none | bf16 (mixed precision on CUDA and MPS)
  compile: false # torch.compile the encoder, head and projector

run:
  name: lejepa_cifar10 # the run directory is <dir>/<name>
  dir: runs
  seed: 0
  resume: false # true = continue the run in <dir>/<name> from its last checkpoint

data:
  dataset: cifar10 # cifar10 | cifar100 | imagenette | folder (<data_dir>/train/<class>/ and test/<class>/)
  data_dir: data
  batch_size: 256 # images; the model sees batch_size * views.num_views views a step
  augmentations: # drawn anew for each view and applied in this order; keys of AUGMENTATIONS in jepa_playground.data.images
    random_resized_crop: {scale: [0.08, 1.0]}
    color_jitter: {brightness: 0.8, contrast: 0.8, saturation: 0.8, hue: 0.2, p: 0.8}
    random_grayscale: {p: 0.2}
    gaussian_blur: {kernel_size: 7, sigma: [0.1, 2.0], p: 0.5}
    random_solarize: {threshold: 128, p: 0.1} # the authors apply it 0.2 of the time, and it then solarises half
    random_horizontal_flip: {p: 0.5}
  num_workers: 4
  fake_data: false

views:
  type: augmented # a key of VIEWS in jepa_playground.views
  num_views: 4

model:
  encoder: vit # a key of ENCODERS in jepa_playground.components
  pool: class_token # class_token | mean (of the patch tokens)
  projector: mlp # mlp | none (its output is what is compared and regularised; evaluation reads the linear head)
  predictor: none # each view's projection is its own prediction
  learned_positions: true # false = fixed sin-cos positions
  image_size: 32
  patch_size: 4
  embedding_dimension: 192
  depth: 6
  num_heads: 3
  drop_path: 0.1
  linear_head_dimension: 512 # width of the embedding that is probed, a linear map of the pooled token
  projector_hidden: [2048, 2048] # width of each hidden layer, any number of them
  projector_activation: relu # relu | gelu
  projector_dimension: 16

loss:
  prediction: mse # mse | l1 | smooth_l1 (between each view's projection and the target)
  target: backprop # backprop | stopgrad (the mean projection of an image's views; both train alike with mse and no normalisation)
  target_normalization: none # none | layer_norm (each target to mean 0 and spread 1)
  regularizer: sigreg # sigreg | vicreg | none (a penalty on the projections against collapse)
  regularizer_weight: 0.0204 # loss = prediction loss + weight * penalty. the paper's lambda of 0.02 is 0.02 / 0.98 here
  sigreg_num_slices: 256 # random directions SIGReg tests along

optimization:
  epochs: 300
  warmup_fraction: 0.0033 # one epoch
  start_lr: 2.0e-5
  lr: 2.0e-3
  final_lr: 1.0e-3
  weight_decay: 0.05
  max_steps: null

logging:
  log_every: 50
  diagnostics_every: 50 # log collapse, gradient and target diagnostics every this many steps and at the last, null for never
  diagnostics: basic # basic | full (also gradient norms by block and by loss term, and images of the spectra behind rankme; adds 3% to training time)
  media_every: null # log images of the patch features and the spectrum for the viewer every this many steps
  snapshot_every: null # save the weights under snapshots/ every this many epochs and at the last, null for never

eval: # watch the encoder while it trains
  online_probe: false
  probe_lr: 1.0e-3
  knn_every: null
```

## lejepa/imagenette_LeJEPA

```yaml
# LeJEPA on Imagenette with the settings of the authors' minimal example: a ViT-S/8 on 128-pixel images.

variant: lejepa # picks the train module in jepa_playground.variants

runtime:
  device: auto # auto | cuda | mps | cpu
  amp: none # none | bf16 (mixed precision on CUDA and MPS)
  compile: false # torch.compile the encoder, head and projector

run:
  name: lejepa_imagenette # the run directory is <dir>/<name>
  dir: runs
  seed: 0
  resume: false # true = continue the run in <dir>/<name> from its last checkpoint

data:
  dataset: imagenette # cifar10 | cifar100 | imagenette | folder (<data_dir>/train/<class>/ and test/<class>/)
  data_dir: data
  batch_size: 256 # images; the model sees batch_size * views.num_views views a step
  augmentations: # drawn anew for each view and applied in this order; keys of AUGMENTATIONS in jepa_playground.data.images
    random_resized_crop: {scale: [0.08, 1.0]}
    color_jitter: {brightness: 0.8, contrast: 0.8, saturation: 0.8, hue: 0.2, p: 0.8}
    random_grayscale: {p: 0.2}
    gaussian_blur: {kernel_size: 7, sigma: [0.1, 2.0], p: 0.5}
    random_solarize: {threshold: 128, p: 0.1} # the authors apply it 0.2 of the time, and it then solarises half
    random_horizontal_flip: {p: 0.5}
  num_workers: 8
  fake_data: false

views:
  type: augmented # a key of VIEWS in jepa_playground.views
  num_views: 4

model:
  encoder: vit # a key of ENCODERS in jepa_playground.components
  pool: class_token # class_token | mean (of the patch tokens)
  projector: mlp # mlp | none (its output is what is compared and regularised; evaluation reads the linear head)
  predictor: none # each view's projection is its own prediction
  learned_positions: true # false = fixed sin-cos positions
  image_size: 128
  patch_size: 8
  embedding_dimension: 384
  depth: 12
  num_heads: 6
  drop_path: 0.1
  linear_head_dimension: 512 # width of the embedding that is probed, a linear map of the pooled token
  projector_hidden: [2048, 2048] # width of each hidden layer, any number of them
  projector_activation: relu # relu | gelu
  projector_dimension: 16

loss:
  prediction: mse # mse | l1 | smooth_l1 (between each view's projection and the target)
  target: backprop # backprop | stopgrad (the mean projection of an image's views; both train alike with mse and no normalisation)
  target_normalization: none # none | layer_norm (each target to mean 0 and spread 1)
  regularizer: sigreg # sigreg | vicreg | none (a penalty on the projections against collapse)
  regularizer_weight: 0.0204 # loss = prediction loss + weight * penalty. the paper's lambda of 0.02 is 0.02 / 0.98 here
  sigreg_num_slices: 256 # random directions SIGReg tests along

optimization:
  epochs: 800
  warmup_fraction: 0.00125 # one epoch
  start_lr: 2.0e-5
  lr: 2.0e-3
  final_lr: 1.0e-3
  weight_decay: 0.05
  max_steps: null

logging:
  log_every: 50
  diagnostics_every: 50 # log collapse, gradient and target diagnostics every this many steps and at the last, null for never
  diagnostics: basic # basic | full (also gradient norms by block and by loss term, and images of the spectra behind rankme; adds 3% to training time in the CIFAR-10 config)
  media_every: null # log images of the patch features and the spectrum for the viewer every this many steps
  snapshot_every: null # save the weights under snapshots/ every this many epochs and at the last, null for never

eval: # watch the encoder while it trains
  online_probe: false
  probe_lr: 1.0e-3
  knn_every: null
```

## lewm/cube_LeWM

```yaml
# LeWM on the Cube episodes its authors publish, with the settings of their code and paper.

variant: lewm # picks the train module in jepa_playground.variants

runtime:
  device: auto # auto | cuda | mps | cpu
  amp: bf16 # none | bf16 (mixed precision on CUDA and MPS); official: bf16
  compile: false # torch.compile the model's parts

run:
  name: lewm_cube # the run directory is <dir>/<name>
  dir: runs
  seed: 0
  resume: false # true = continue the run in <dir>/<name> from its last checkpoint

data:
  path: data/cube.lance # a Lance episode dataset with "pixels" and "action" columns
  frameskip: 5 # rows between two frames of a window; a step's action is the 5 actions in between
  test_fraction: 0.1 # about this share of the episodes is held out of training, for evaluation
  split_seed: 0 # which episodes are held out; the same for every run.seed
  batch_size: 128
  num_workers: 6
  fake_data: false # true = a few episodes of noise, for tests and benchmarks

views:
  type: windows # a key of VIEWS in jepa_playground.views
  num_frames: 4 # frames of a window; the predictor sees all but the last. official code: 4

model:
  encoder: vit # a key of ENCODERS in jepa_playground.components
  pool: class_token # class_token | mean (of the patch tokens)
  projector: mlp # mlp | none (its output is the latent, which is predicted, regularised and planned in)
  image_size: 224
  patch_size: 14
  embedding_dimension: 192 # ViT-tiny, as the official encoder
  depth: 12
  num_heads: 3
  norm_eps: 1.0e-12 # the layer norm epsilon of the Hugging Face ViT the official code uses
  action_dimension: 5 # of one environment action; the model's input is frameskip times this
  projector_hidden: [2048] # width of each hidden layer, any number of them
  projector_activation: gelu # relu | gelu
  projector_dimension: 192 # width of the latent
  predictor: causal_adaln # causal_adaln | none (no predictor: the next latent is guessed to be the same)
  predictor_depth: 6
  predictor_num_heads: 16
  predictor_head_dimension: 64
  predictor_mlp_dimension: 2048
  predictor_dropout: 0.1
  predictor_output_hidden: 2048 # hidden width of the MLP that ends the predictor
  predictor_smoothed_dimension: 10 # width of the first layer that reads the actions. official code: 10

loss:
  prediction: mse # mse | l1 | smooth_l1 (between each predicted latent and the next frame's)
  target: backprop # backprop | stopgrad (whether the loss also reaches the encoder through the next frame's latent)
  target_normalization: none # none | layer_norm (each target to mean 0 and spread 1)
  regularizer: sigreg # sigreg | vicreg | none (a penalty on each time step's latents against collapse)
  regularizer_input: context_and_target # context_and_target (every frame of a window) | context (all but the last)
  regularizer_weight: 0.09 # lambda: loss = prediction loss + lambda * penalty. official code: 0.09; paper: 0.1
  sigreg_num_slices: 1024 # random directions SIGReg tests along

optimization:
  epochs: 10 # paper: 10; the official config says 100
  warmup_fraction: 0.01 # of all steps
  start_lr: 5.0e-7 # the official warmup starts at a hundredth of lr
  lr: 5.0e-5
  final_lr: 0.0
  weight_decay: 1.0e-3
  grad_clip: 1.0 # largest gradient norm; null = no clipping
  max_steps: null

logging:
  log_every: 50
  diagnostics_every: 50 # log collapse, gradient, target and action diagnostics every this many steps and at the last, null for never
  diagnostics: basic # basic | full (also gradient norms by block and by loss term, every rollout length, the error of predicting no change, and images of the spectra behind rankme; adds 2.5% to training time in the TwoRoom config)
  media_every: null # log images of the patch features and the spectrum for the viewer every this many steps
  snapshot_every: null # save the weights under snapshots/ every this many epochs and at the last, null for never
```

## lewm/pusht_LeWM

```yaml
# LeWM on the PushT episodes its authors publish, with the settings of their code and paper.

variant: lewm # picks the train module in jepa_playground.variants

runtime:
  device: auto # auto | cuda | mps | cpu
  amp: bf16 # none | bf16 (mixed precision on CUDA and MPS); official: bf16
  compile: false # torch.compile the model's parts

run:
  name: lewm_pusht # the run directory is <dir>/<name>
  dir: runs
  seed: 0
  resume: false # true = continue the run in <dir>/<name> from its last checkpoint

data:
  path: data/pusht_expert_train.lance # a Lance episode dataset with "pixels" and "action" columns
  frameskip: 5 # rows between two frames of a window; a step's action is the 5 actions in between
  test_fraction: 0.1 # about this share of the episodes is held out of training, for evaluation
  split_seed: 0 # which episodes are held out; the same for every run.seed
  batch_size: 128
  num_workers: 6
  fake_data: false # true = a few episodes of noise, for tests and benchmarks

views:
  type: windows # a key of VIEWS in jepa_playground.views
  num_frames: 4 # frames of a window; the predictor sees all but the last. official code: 4

model:
  encoder: vit # a key of ENCODERS in jepa_playground.components
  pool: class_token # class_token | mean (of the patch tokens)
  projector: mlp # mlp | none (its output is the latent, which is predicted, regularised and planned in)
  image_size: 224
  patch_size: 14
  embedding_dimension: 192 # ViT-tiny, as the official encoder
  depth: 12
  num_heads: 3
  norm_eps: 1.0e-12 # the layer norm epsilon of the Hugging Face ViT the official code uses
  action_dimension: 2 # of one environment action; the model's input is frameskip times this
  projector_hidden: [2048] # width of each hidden layer, any number of them
  projector_activation: gelu # relu | gelu
  projector_dimension: 192 # width of the latent
  predictor: causal_adaln # causal_adaln | none (no predictor: the next latent is guessed to be the same)
  predictor_depth: 6
  predictor_num_heads: 16
  predictor_head_dimension: 64
  predictor_mlp_dimension: 2048
  predictor_dropout: 0.1
  predictor_output_hidden: 2048 # hidden width of the MLP that ends the predictor
  predictor_smoothed_dimension: 10 # width of the first layer that reads the actions. official code: 10

loss:
  prediction: mse # mse | l1 | smooth_l1 (between each predicted latent and the next frame's)
  target: backprop # backprop | stopgrad (whether the loss also reaches the encoder through the next frame's latent)
  target_normalization: none # none | layer_norm (each target to mean 0 and spread 1)
  regularizer: sigreg # sigreg | vicreg | none (a penalty on each time step's latents against collapse)
  regularizer_input: context_and_target # context_and_target (every frame of a window) | context (all but the last)
  regularizer_weight: 0.09 # lambda: loss = prediction loss + lambda * penalty. official code: 0.09; paper: 0.1
  sigreg_num_slices: 1024 # random directions SIGReg tests along

optimization:
  epochs: 10 # paper: 10; the official config says 100
  warmup_fraction: 0.01 # of all steps
  start_lr: 5.0e-7 # the official warmup starts at a hundredth of lr
  lr: 5.0e-5
  final_lr: 0.0
  weight_decay: 1.0e-3
  grad_clip: 1.0 # largest gradient norm; null = no clipping
  max_steps: null

logging:
  log_every: 50
  diagnostics_every: 50 # log collapse, gradient, target and action diagnostics every this many steps and at the last, null for never
  diagnostics: basic # basic | full (also gradient norms by block and by loss term, every rollout length, the error of predicting no change, and images of the spectra behind rankme; adds 2.5% to training time in the TwoRoom config)
  media_every: null # log images of the patch features and the spectrum for the viewer every this many steps
  snapshot_every: null # save the weights under snapshots/ every this many epochs and at the last, null for never
```

## lewm/reacher_LeWM

```yaml
# LeWM on the Reacher episodes its authors publish, with the settings of their code and paper.

variant: lewm # picks the train module in jepa_playground.variants

runtime:
  device: auto # auto | cuda | mps | cpu
  amp: bf16 # none | bf16 (mixed precision on CUDA and MPS); official: bf16
  compile: false # torch.compile the model's parts

run:
  name: lewm_reacher # the run directory is <dir>/<name>
  dir: runs
  seed: 0
  resume: false # true = continue the run in <dir>/<name> from its last checkpoint

data:
  path: data/reacher.lance # a Lance episode dataset with "pixels" and "action" columns
  frameskip: 5 # rows between two frames of a window; a step's action is the 5 actions in between
  test_fraction: 0.1 # about this share of the episodes is held out of training, for evaluation
  split_seed: 0 # which episodes are held out; the same for every run.seed
  batch_size: 128
  num_workers: 6
  fake_data: false # true = a few episodes of noise, for tests and benchmarks

views:
  type: windows # a key of VIEWS in jepa_playground.views
  num_frames: 4 # frames of a window; the predictor sees all but the last. official code: 4

model:
  encoder: vit # a key of ENCODERS in jepa_playground.components
  pool: class_token # class_token | mean (of the patch tokens)
  projector: mlp # mlp | none (its output is the latent, which is predicted, regularised and planned in)
  image_size: 224
  patch_size: 14
  embedding_dimension: 192 # ViT-tiny, as the official encoder
  depth: 12
  num_heads: 3
  norm_eps: 1.0e-12 # the layer norm epsilon of the Hugging Face ViT the official code uses
  action_dimension: 2 # of one environment action; the model's input is frameskip times this
  projector_hidden: [2048] # width of each hidden layer, any number of them
  projector_activation: gelu # relu | gelu
  projector_dimension: 192 # width of the latent
  predictor: causal_adaln # causal_adaln | none (no predictor: the next latent is guessed to be the same)
  predictor_depth: 6
  predictor_num_heads: 16
  predictor_head_dimension: 64
  predictor_mlp_dimension: 2048
  predictor_dropout: 0.1
  predictor_output_hidden: 2048 # hidden width of the MLP that ends the predictor
  predictor_smoothed_dimension: 10 # width of the first layer that reads the actions. official code: 10

loss:
  prediction: mse # mse | l1 | smooth_l1 (between each predicted latent and the next frame's)
  target: backprop # backprop | stopgrad (whether the loss also reaches the encoder through the next frame's latent)
  target_normalization: none # none | layer_norm (each target to mean 0 and spread 1)
  regularizer: sigreg # sigreg | vicreg | none (a penalty on each time step's latents against collapse)
  regularizer_input: context_and_target # context_and_target (every frame of a window) | context (all but the last)
  regularizer_weight: 0.09 # lambda: loss = prediction loss + lambda * penalty. official code: 0.09; paper: 0.1
  sigreg_num_slices: 1024 # random directions SIGReg tests along

optimization:
  epochs: 10 # paper: 10; the official config says 100
  warmup_fraction: 0.01 # of all steps
  start_lr: 5.0e-7 # the official warmup starts at a hundredth of lr
  lr: 5.0e-5
  final_lr: 0.0
  weight_decay: 1.0e-3
  grad_clip: 1.0 # largest gradient norm; null = no clipping
  max_steps: null

logging:
  log_every: 50
  diagnostics_every: 50 # log collapse, gradient, target and action diagnostics every this many steps and at the last, null for never
  diagnostics: basic # basic | full (also gradient norms by block and by loss term, every rollout length, the error of predicting no change, and images of the spectra behind rankme; adds 2.5% to training time in the TwoRoom config)
  media_every: null # log images of the patch features and the spectrum for the viewer every this many steps
  snapshot_every: null # save the weights under snapshots/ every this many epochs and at the last, null for never
```

## lewm/scene_LeWM

```yaml
# LeWM on the Scene episodes published with stable-worldmodel, with the settings of the Cube config.

variant: lewm # picks the train module in jepa_playground.variants

runtime:
  device: auto # auto | cuda | mps | cpu
  amp: bf16 # none | bf16 (mixed precision on CUDA and MPS); official: bf16
  compile: false # torch.compile the model's parts

run:
  name: lewm_scene # the run directory is <dir>/<name>
  dir: runs
  seed: 0
  resume: false # true = continue the run in <dir>/<name> from its last checkpoint

data:
  path: data/ogb_scene_single.lance # a Lance episode dataset with "pixels" and "action" columns
  frameskip: 5 # rows between two frames of a window; a step's action is the 5 actions in between
  test_fraction: 0.1 # about this share of the episodes is held out of training, for evaluation
  split_seed: 0 # which episodes are held out; the same for every run.seed
  batch_size: 128
  num_workers: 6
  fake_data: false # true = a few episodes of noise, for tests and benchmarks

views:
  type: windows # a key of VIEWS in jepa_playground.views
  num_frames: 4 # frames of a window; the predictor sees all but the last. official code: 4

model:
  encoder: vit # a key of ENCODERS in jepa_playground.components
  pool: class_token # class_token | mean (of the patch tokens)
  projector: mlp # mlp | none (its output is the latent, which is predicted, regularised and planned in)
  image_size: 224
  patch_size: 14
  embedding_dimension: 192 # ViT-tiny, as the official encoder
  depth: 12
  num_heads: 3
  norm_eps: 1.0e-12 # the layer norm epsilon of the Hugging Face ViT the official code uses
  action_dimension: 5 # of one environment action; the model's input is frameskip times this
  projector_hidden: [2048] # width of each hidden layer, any number of them
  projector_activation: gelu # relu | gelu
  projector_dimension: 192 # width of the latent
  predictor: causal_adaln # causal_adaln | none (no predictor: the next latent is guessed to be the same)
  predictor_depth: 6
  predictor_num_heads: 16
  predictor_head_dimension: 64
  predictor_mlp_dimension: 2048
  predictor_dropout: 0.1
  predictor_output_hidden: 2048 # hidden width of the MLP that ends the predictor
  predictor_smoothed_dimension: 10 # width of the first layer that reads the actions. official code: 10

loss:
  prediction: mse # mse | l1 | smooth_l1 (between each predicted latent and the next frame's)
  target: backprop # backprop | stopgrad (whether the loss also reaches the encoder through the next frame's latent)
  target_normalization: none # none | layer_norm (each target to mean 0 and spread 1)
  regularizer: sigreg # sigreg | vicreg | none (a penalty on each time step's latents against collapse)
  regularizer_input: context_and_target # context_and_target (every frame of a window) | context (all but the last)
  regularizer_weight: 0.09 # lambda: loss = prediction loss + lambda * penalty. official code: 0.09; paper: 0.1
  sigreg_num_slices: 1024 # random directions SIGReg tests along

optimization:
  epochs: 10 # paper: 10; the official config says 100
  warmup_fraction: 0.01 # of all steps
  start_lr: 5.0e-7 # the official warmup starts at a hundredth of lr
  lr: 5.0e-5
  final_lr: 0.0
  weight_decay: 1.0e-3
  grad_clip: 1.0 # largest gradient norm; null = no clipping
  max_steps: null

logging:
  log_every: 50
  diagnostics_every: 50 # log collapse, gradient, target and action diagnostics every this many steps and at the last, null for never
  diagnostics: basic # basic | full (also gradient norms by block and by loss term, every rollout length, the error of predicting no change, and images of the spectra behind rankme; adds 2.5% to training time in the TwoRoom config)
  media_every: null # log images of the patch features and the spectrum for the viewer every this many steps
  snapshot_every: null # save the weights under snapshots/ every this many epochs and at the last, null for never
```

## lewm/tworoom_LeWM

```yaml
# LeWM on the TwoRoom episodes its authors publish, with the settings of their code and paper.

variant: lewm # picks the train module in jepa_playground.variants

runtime:
  device: auto # auto | cuda | mps | cpu
  amp: bf16 # none | bf16 (mixed precision on CUDA and MPS); official: bf16
  compile: false # torch.compile the model's parts

run:
  name: lewm_tworoom # the run directory is <dir>/<name>
  dir: runs
  seed: 0
  resume: false # true = continue the run in <dir>/<name> from its last checkpoint

data:
  path: data/tworoom.lance # a Lance episode dataset with "pixels" and "action" columns
  frameskip: 5 # rows between two frames of a window; a step's action is the 5 actions in between
  test_fraction: 0.1 # about this share of the episodes is held out of training, for evaluation
  split_seed: 0 # which episodes are held out; the same for every run.seed
  batch_size: 128
  num_workers: 6
  fake_data: false # true = a few episodes of noise, for tests and benchmarks

views:
  type: windows # a key of VIEWS in jepa_playground.views
  num_frames: 4 # frames of a window; the predictor sees all but the last. official code: 4; paper: 2 for TwoRoom

model:
  encoder: vit # a key of ENCODERS in jepa_playground.components
  pool: class_token # class_token | mean (of the patch tokens)
  projector: mlp # mlp | none (its output is the latent, which is predicted, regularised and planned in)
  image_size: 224
  patch_size: 14
  embedding_dimension: 192 # ViT-tiny, as the official encoder
  depth: 12
  num_heads: 3
  norm_eps: 1.0e-12 # the layer norm epsilon of the Hugging Face ViT the official code uses
  action_dimension: 2 # of one environment action; the model's input is frameskip times this
  projector_hidden: [2048] # width of each hidden layer, any number of them
  projector_activation: gelu # relu | gelu
  projector_dimension: 192 # width of the latent
  predictor: causal_adaln # causal_adaln | none (no predictor: the next latent is guessed to be the same)
  predictor_depth: 6
  predictor_num_heads: 16
  predictor_head_dimension: 64
  predictor_mlp_dimension: 2048
  predictor_dropout: 0.1
  predictor_output_hidden: 2048 # hidden width of the MLP that ends the predictor
  predictor_smoothed_dimension: 10 # width of the first layer that reads the actions. official code: 10

loss:
  prediction: mse # mse | l1 | smooth_l1 (between each predicted latent and the next frame's)
  target: backprop # backprop | stopgrad (whether the loss also reaches the encoder through the next frame's latent)
  target_normalization: none # none | layer_norm (each target to mean 0 and spread 1)
  regularizer: sigreg # sigreg | vicreg | none (a penalty on each time step's latents against collapse)
  regularizer_input: context_and_target # context_and_target (every frame of a window) | context (all but the last)
  regularizer_weight: 0.09 # lambda: loss = prediction loss + lambda * penalty. official code: 0.09; paper: 0.1
  sigreg_num_slices: 1024 # random directions SIGReg tests along

optimization:
  epochs: 10 # paper: 10; the official config says 100
  warmup_fraction: 0.01 # of all steps
  start_lr: 5.0e-7 # the official warmup starts at a hundredth of lr
  lr: 5.0e-5
  final_lr: 0.0
  weight_decay: 1.0e-3
  grad_clip: 1.0 # largest gradient norm; null = no clipping
  max_steps: null

logging:
  log_every: 50
  diagnostics_every: 50 # log collapse, gradient, target and action diagnostics every this many steps and at the last, null for never
  diagnostics: basic # basic | full (also gradient norms by block and by loss term, every rollout length, the error of predicting no change, and images of the spectra behind rankme; adds 2.5% to training time)
  media_every: null # log images of the patch features and the spectrum for the viewer every this many steps
  snapshot_every: null # save the weights under snapshots/ every this many epochs and at the last, null for never
```

## vjepa/kinetics400_VJEPA

```yaml
# train V-JEPA on a subset of Kinetics-400.

variant: vjepa # picks the train module in jepa_playground.variants

runtime:
  device: auto # auto | cuda | mps | cpu
  amp: none # none | bf16 (mixed precision on CUDA and MPS)
  compile: false # torch.compile the encoders and predictor

run:
  name: vjepa_kinetics400 # the run directory is <dir>/<name>
  dir: runs
  seed: 0
  resume: false # true = continue the run in <dir>/<name> from its last checkpoint

data:
  dataset: kinetics400
  data_dir: data/kinetics400
  test_fraction: 0.1 # about this share of the videos is held out of training to test on; 0 = train on all
  batch_size: 32
  frameskip: 4
  augmentations: # applied in this order to each training clip; keys of AUGMENTATIONS in jepa_playground.data.images
    random_resized_crop: {scale: [0.3, 1.0], ratio: [0.75, 1.35]}
    random_horizontal_flip: {p: 0.5}
  num_workers: 0
  fake_data: false

views:
  type: multiblock_3d # a key of VIEWS in jepa_playground.views
  num_target_blocks: [8, 2] # merged into one target, for each mask
  spatial_scales: [0.15, 0.7] # share of a frame each of those blocks covers, for each mask
  target_aspect_ratio: [0.75, 1.5]
  min_keep: 4

model:
  encoder: vit # a key of ENCODERS in jepa_playground.components
  projector: none # none | mlp (its output is what is predicted, compared and regularised; evaluation reads the encoder)
  predictor: transformer # a key of PREDICTORS
  image_size: 64
  patch_size: 8
  num_frames: 16
  tubelet_size: 2
  embedding_dimension: 192
  depth: 6
  num_heads: 3
  projector_hidden: [2048] # width of each hidden layer, any number of them
  projector_activation: gelu # gelu | relu
  projector_dimension: 192
  predictor_dimension: 96
  predictor_depth: 4
  predictor_num_heads: 3

loss:
  prediction: l1 # l1 | smooth_l1 | mse
  target: ema # ema | stopgrad (same encoder, no gradient) | backprop (same encoder, with gradient)
  target_normalization: layer_norm # layer_norm (each target token to mean 0 and spread 1) | none
  regularizer: none # none | sigreg | vicreg (a penalty on the embeddings against collapse)
  regularizer_input: context # context | context_and_target (also the whole video, which needs target: backprop)
  regularizer_weight: 0.05
  sigreg_num_slices: 256 # random directions SIGReg tests along

optimization:
  epochs: 100
  warmup_fraction: 0.1333 # official paper did 12k warmup of 90k iterations
  schedule_scale: 1.25
  start_lr: 2.0e-4
  lr: 6.25e-4
  final_lr: 1.0e-6
  weight_decay: 0.04
  final_weight_decay: 0.4
  ema: [0.998, 1.0]
  max_steps: null

logging:
  log_every: 20
  diagnostics_every: 500 # log collapse, gradient and target diagnostics every this many steps and at the last, null for never; takes as long as 14 steps on 384 held-out clips, less with fewer
  diagnostics: basic # basic | full (also gradient norms by block and by loss term, and images of the spectra behind rankme; adds under 0.1% to training time, 0.2% with a regularizer)
  media_every: null # log images of the masks, prediction error and features for the viewer every this many steps
  snapshot_every: null # save the weights under snapshots/ every this many epochs and at the last, null for never

eval: # watch the target encoder while it trains
  online_probe: false
  probe_lr: 1.0e-3
  knn_every: null
```

## vjepa2/kinetics400_VJEPA2

```yaml
# train V-JEPA 2 on a subset of Kinetics-400.
# main phase on 16-frame clips, then a cooldown on 32-frame clips.

variant: vjepa2 # picks the train module in jepa_playground.variants

pretrain_checkpoint: null # null = run pretrain; a checkpoint path = skip it, start the cooldown from its "model"

runtime:
  device: auto # auto | cuda | mps | cpu
  amp: none # none | bf16 (mixed precision on CUDA and MPS)
  compile: false # torch.compile the encoders and predictor

run:
  name: vjepa2_kinetics400 # the run directory is <dir>/<name>
  dir: runs
  seed: 0
  resume: false # true = continue the run in <dir>/<name> from its last checkpoint

data:
  dataset: kinetics400
  data_dir: data/kinetics400
  test_fraction: 0.1 # about this share of the videos is held out of training to test on; 0 = train on all
  frameskip: 4
  augmentations: # applied in this order to each training clip; keys of AUGMENTATIONS in jepa_playground.data.images
    random_resized_crop: {scale: [0.3, 1.0], ratio: [0.75, 1.35]}
    random_horizontal_flip: {p: 0.5}
  num_workers: 0
  fake_data: false

views:
  type: multiblock_3d # a key of VIEWS in jepa_playground.views
  num_target_blocks: [8, 2] # merged into one target, for each mask
  spatial_scales: [0.15, 0.7] # share of a frame each of those blocks covers, for each mask
  target_aspect_ratio: [0.75, 1.5]
  min_keep: 4

model:
  encoder: vit_rope # a key of ENCODERS in jepa_playground.components
  projector: none # none | mlp (its output is what is predicted, compared and regularised; evaluation reads the encoder)
  predictor: transformer_rope # a key of PREDICTORS
  image_size: 64
  patch_size: 8
  tubelet_size: 2
  embedding_dimension: 192
  depth: 6
  num_heads: 3
  projector_hidden: [2048] # width of each hidden layer, any number of them
  projector_activation: gelu # gelu | relu
  projector_dimension: 192
  predictor_dimension: 96
  predictor_depth: 4
  predictor_num_heads: 3

loss:
  prediction: l1 # l1 | smooth_l1 | mse
  target: ema # ema | stopgrad (same encoder, no gradient) | backprop (same encoder, with gradient)
  target_normalization: layer_norm # layer_norm (each target token to mean 0 and spread 1) | none
  regularizer: none # none | sigreg | vicreg (a penalty on the embeddings against collapse)
  regularizer_input: context # context | context_and_target (also the whole video, which needs target: backprop)
  regularizer_weight: 0.05
  sigreg_num_slices: 256 # random directions SIGReg tests along

optimization:
  start_lr: 1.0e-4 # official: 1e-4
  lr: 5.25e-4 # official: 5.25e-4, held constant after warmup
  final_lr: 1.0e-6 # official cooldown: 1e-6
  weight_decay: 0.04 # official: 0.04, constant
  ema: 0.998 # official: 0.99925, constant; our runs are far shorter

phases:
  pretrain:
    num_frames: 16
    batch_size: 32
    epochs: 90
    warmup_fraction: 0.15 # official: 40 epochs x 300 steps = 12k warmup steps, then constant
    max_steps: null
  cooldown:
    num_frames: 32 # official: 16 -> 64 frames
    batch_size: 16 # twice the tokens per clip, so half the clips per batch
    epochs: 10
    max_steps: null

logging:
  log_every: 20
  diagnostics_every: 500 # log collapse, gradient and target diagnostics every this many steps and at the last, null for never; takes as long as 14 steps on 384 held-out clips, or 30 in cooldown, less with fewer
  diagnostics: basic # basic | full (also gradient norms by block and by loss term, and images of the spectra behind rankme; adds under 0.1% to training time, under 0.2% with a regularizer)
  media_every: null # log images of the masks, prediction error and features for the viewer every this many steps
  snapshot_every: null # save the weights under snapshots/ every this many epochs and at the last, null for never

eval: # watch the target encoder while it trains
  online_probe: false
  probe_lr: 1.0e-3
  knn_every: null
```

## vjepa2/toy_VJEPA2_AC

```yaml
# train V-JEPA 2-AC on toy_world episodes, on top of the frozen V-JEPA 2 encoder.

variant: vjepa2_ac # picks the train module in jepa_playground.variants

encoder_checkpoint: runs/vjepa2_kinetics400/ckpt.pt # null = random frozen encoder (baseline)

runtime:
  device: auto # auto | cuda | mps | cpu
  amp: none # none | bf16 (mixed precision on CUDA and MPS)
  compile: false # torch.compile the encoders and predictor

run:
  name: vjepa2_ac_toy # the run directory is <dir>/<name>
  dir: runs
  seed: 0
  resume: false # true = continue the run in <dir>/<name> from its last checkpoint

data:
  num_episodes: 4000
  batch_size: 32
  num_workers: 0
  held_out_episodes: 200 # episodes training never draws, for jepa_playground.eval
  held_out_frames: 32 # their length; a planning goal is at most this many steps from a start

views:
  type: windows # a key of VIEWS in jepa_playground.views
  num_frames: 8 # frames of a window; the predictor sees all but the last. official: 8 at 4 fps

model: # the first seven are the encoder's, and are replaced by those of the run behind encoder_checkpoint
  encoder: vit_rope # a key of ENCODERS in jepa_playground.components
  image_size: 64
  patch_size: 8
  tubelet_size: 2
  embedding_dimension: 192
  depth: 6
  num_heads: 3
  predictor: block_causal # the only one of PREDICTORS that takes the tokens of a frame and actions
  predictor_dimension: 192 # official: 1024 wide, 24 deep (300M parameters)
  predictor_depth: 6
  predictor_num_heads: 3

loss:
  prediction: l1 # l1 | smooth_l1 | mse
  rollout_steps: 2 # predictions the rollout makes, each fed back in for the next. official: 2

optimization: # lr rises in a line, holds at its peak, then falls in a line, as in the official code
  epochs: 15
  warmup_fraction: 0.05 # official: 15 of 315 epochs
  decay_fraction: 0.05 # official: 15 of 315 epochs
  start_lr: 7.5e-5 # official: 7.5e-5
  lr: 4.25e-4 # official: 4.25e-4
  final_lr: 0.0 # official: 0
  weight_decay: 0.04
  max_steps: null

logging:
  log_every: 50
  diagnostics_every: 50 # log collapse, gradient, target and action diagnostics every this many steps and at the last, null for never
  diagnostics: basic # basic | full (also gradient norms by block and by loss term, every rollout length, the error of predicting no change, and images of the spectra behind rankme; adds 2% to training time)
  media_every: null # log an image of the prediction error by patch for the viewer every this many steps
  snapshot_every: null # save the weights under snapshots/ every this many epochs and at the last, null for never
```

## ijepa/sweeps/cifar10_lr_prediction

```yaml
# 2 learning rates x 2 prediction losses x 3 seeds = 12 runs.

config: ijepa/cifar10_IJEPA

settings:
  optimization.lr: [1.0e-3, 3.0e-4]
  loss.prediction: [smooth_l1, mse]
  optimization.epochs: [100] # the same in every run, so not in the run names

seeds: [0, 1, 2]

eval: # what to write after `jepa-playground eval <run>`
  - probe=knn,linear
```
