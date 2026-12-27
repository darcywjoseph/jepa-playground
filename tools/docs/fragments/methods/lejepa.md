LeJEPA trains one encoder, with no EMA copy, no stop-gradient and no predictor. It augments each image several times and
pulls the projection of each view towards the mean projection of that image's views. SIGReg keeps the projections from
collapsing. It is a penalty on how far the projections of a batch are from a standard normal, measured along random
directions.

CIFAR-10 and Imagenette are downloaded to `data/` the first time you train on them. The projector serves the loss alone.
The probes read the output of the linear head before it.
