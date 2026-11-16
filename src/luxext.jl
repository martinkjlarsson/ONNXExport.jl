"""
    recurrent_act_attr(act)

Map an activation function to its ONNX name, alpha, and beta attributes.

The ONNX operators [RNN](https://onnx.ai/onnx/operators/onnx__RNN.html),
[LSTM](https://onnx.ai/onnx/operators/onnx__LSTM.html), and
[GRU](https://onnx.ai/onnx/operators/onnx__GRU.html) support setting the activation
functions used. This is done by providing the name of the activation as a `String` together
with two `Float32` parameters alpha and beta. `recurrent_act_attr` maps a Julia function
this tuple of parameters: `(name, alpha, beta)::Tuple{String,Float32,Float32}`.
Unused parameters must be set to something, e.g., NaN32.

The activation functions supported by ONNX are:
```julia
Relu(x)             = max(0, x)
Tanh(x)             = tanh(x)
Sigmoid(x)          = 1 / (1 + exp(-x))
Affine(x)           = alpha*x + beta
LeakyRelu(x)        = ifelse(x >= 0, x, alpha*x)
ThresholdedRelu(x)  = ifelse(x >= alpha, x, 0)
ScaledTanh(x)       = alpha * tanh(beta*x)
HardSigmoid(x)      = clamp(alpha*x + beta, 0, 1)
Elu(x)              = ifelse(x >= 0, x, alpha*(exp(x) - 1))
Softsign(x)         = x/(1 + abs(x))
Softplus(x)         = log(1 + exp(x))
```

Mappings for the following Julia functions are already implemented:
`relu`, `tanh`, `tanh_fast`, `sigmoid`, `sigmoid_fast`, `identity`, `leakyrelu`, `trelu`,
`hardsigmoid`, `celu`, `elu`, `softsign`, and `softplus`. Furthermore, `Base.Fix2` can be
used on `leakyrelu`, `trelu`, and `elu` to set their single parameter.

# Examples
```julia
myleakyrelu(x) = leakyrelu(x, oftype(x, 0.05))
ONNXExport.recurrent_act_attr(::typeof(myleakyrelu)) = ("LeakyRelu", 0.05f0, NaN32)
```
"""
function recurrent_act_attr end
