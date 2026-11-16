# Supported NNlib Functions

## Activation Functions
- [x] NNlib.celu
- [x] NNlib.elu
- [x] NNlib.gelu
- [x] NNlib.gelu_tanh
- [x] NNlib.gelu_sigmoid
- [x] NNlib.gelu_erf
- [x] NNlib.hardsigmoid
- [x] NNlib.sigmoid_fast
- [x] NNlib.hardtanh
- [x] NNlib.tanh_fast
- [x] NNlib.leakyrelu
- [x] NNlib.lisht
- [x] NNlib.logcosh
- [x] NNlib.logsigmoid
- [x] NNlib.mish
- [x] NNlib.relu
- [x] NNlib.relu6
- [x] NNlib.rrelu
- [x] NNlib.selu
- [x] NNlib.sigmoid
- [x] NNlib.softplus
- [x] NNlib.softshrink
- [x] NNlib.softsign
- [x] NNlib.swish
- [x] NNlib.hardswish
- [x] NNlib.tanhshrink
- [x] NNlib.trelu

## Attention
- [ ] NNlib.dot_product_attention
- [ ] NNlib.scaled_dot_product_attention_with_weights
- [ ] NNlib.make_causal_mask
- [ ] NNlib.is_fused_attention

## Rotary Position Embedding
- [ ] NNlib.rotary_embedding_table
- [ ] NNlib.apply_rotary_embedding

## State-Space and Linear-Attention Layers
- [ ] NNlib.causal_conv1d
- [ ] NNlib.ssd_scan
- [ ] NNlib.gated_delta_rule

## Softmax
- [x] NNlib.softmax
- [ ] NNlib.softmax!
- [x] NNlib.logsoftmax
- [ ] NNlib.logsoftmax!

## Pooling
- [x] NNlib.maxpool
- [x] NNlib.meanpool
- [x] NNlib.lpnormpool

## Padding
- [x] NNlib.pad_reflect
- [x] NNlib.pad_symmetric
- [x] NNlib.pad_circular
- [x] NNlib.pad_repeat
- [x] NNlib.pad_constant
- [x] NNlib.pad_zeros

## Convolution
- [x] NNlib.conv
- [x] NNlib.depthwiseconv
- [ ] NNlib.unfold
- [x] NNlib.fold

## Upsampling
- [x] NNlib.upsample_nearest
- [x] NNlib.upsample_linear
- [x] NNlib.upsample_bilinear
- [x] NNlib.upsample_trilinear
- [x] NNlib.pixel_shuffle

## Rotation
- [x] NNlib.imrotate

## Batched Operations
- [x] NNlib.batched_mul
- [ ] NNlib.batched_mul!
- [x] NNlib.batched_adjoint
- [x] NNlib.batched_transpose
- [x] NNlib.batched_vec

## Gather and Scatter
- [x] NNlib.gather
- [ ] NNlib.gather!
- [x] NNlib.scatter
- [ ] NNlib.scatter!

## Sampling
- [x] NNlib.grid_sample

## Normalization
- [ ] NNlib.normalise
- [ ] NNlib.batchnorm
- [ ] NNlib.instancenorm
- [ ] NNlib.groupnorm
- [ ] NNlib.layernorm
- [ ] NNlib.rmsnorm

## Losses
- [ ] NNlib.ctc_loss

## Miscellaneous
- [x] NNlib.logsumexp
- [x] NNlib.glu
- [ ] NNlib.within_gradient
- [ ] NNlib.bias_act!

## Audio
### Window Functions
- [x] NNlib.hann_window
- [x] NNlib.hamming_window

### Spectral
- [x] NNlib.stft *(via the wrapper ONNXExport.stft)*
- [ ] NNlib.istft
- [x] NNlib.power_to_db
- [x] NNlib.db_to_power

### Spectrogram
- [ ] NNlib.melscale_filterbanks
- [ ] NNlib.spectrogram
