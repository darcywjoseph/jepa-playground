V-JEPA hides blocks of patches through every frame of a clip and predicts their embeddings from the patches that are
left. The targets come from a second encoder, which sees the whole clip. It is an exponential moving average (EMA) of
the encoder being trained and gets no gradient. V-JEPA relies on that copy to avoid collapse. The shipped loss has no
penalty on the embeddings.

Kinetics-400 is not downloaded for you. The [data guide](../guides/data.md) says which files to fetch and where to put
them. The first run decodes every video and keeps the frames in a cache file in `data.data_dir`. A new
`model.image_size` or `data.frameskip` means decoding them again.

The probes read the EMA copy, on the clip at the centre of each video.
