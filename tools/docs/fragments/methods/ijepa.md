I-JEPA hides four blocks of an image's patches and predicts their embeddings from the patches around them. The targets
come from a second encoder, which sees the whole image. It is an exponential moving average (EMA) of the encoder being
trained and gets no gradient. I-JEPA relies on that copy to avoid collapse. The shipped loss has no penalty on the
embeddings.

CIFAR-10 is downloaded to `data/` the first time you train. The probes read the EMA copy, averaged over the patches, not
the encoder that the gradients train.
