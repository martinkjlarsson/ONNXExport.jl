# ONNXExport.jl

[![Build Status](https://github.com/martinkjlarsson/ONNXExport.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/martinkjlarsson/ONNXExport.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Code Style: Blue](https://img.shields.io/badge/code%20style-blue-4495d1.svg)](https://github.com/JuliaDiff/BlueStyle)
[![Aqua QA](https://juliatesting.github.io/Aqua.jl/dev/assets/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)
[![JET](https://img.shields.io/badge/%F0%9F%9B%A9%EF%B8%8F_tested_with-JET.jl-233f9a)](https://github.com/aviatesk/JET.jl)

**This package is under active development and is not registered. Feel free to file issues.**

---

ONNXExport traces Julia functions and exports them as [ONNX](https://onnx.ai/) models. The package cannot import or run models.

Install using
```julia
] add https://github.com/martinkjlarsson/ONNXExport.jl.git
```

# Examples
The exported models can be inspected using [netron](https://netron.app/).

```julia
using ONNXExport

f(x, y) = x .+ y .- 3
ONNXExport.save("model.onnx", f, rand(Float32, 3, 4), rand(Float32, 3))
```
All inputs to and outputs from the function `f` must be `AbstractArray`s, `Number`s, or tuples thereof. To export Lux models, we wrap `Lux.apply` in a function respecting this.
```julia
using ONNXExport, Lux, Random

model = Chain(Dense(16 => 8, relu), Dense(8 => 2))

rng = Random.default_rng()
ps, st = Lux.setup(rng, model)
st = Lux.testmode(st)

f(x) = first(Lux.apply(model, x, ps, st))
ONNXExport.save("model.onnx", f, ArraySpec(16, :N))
```
The last arguments to `ONNXExport.save` can be example inputs from which types and sizes are inferred. Alternatively, this information can be provided explicitly using `ArraySpec` or `ScalarSpec`, which also allows for symbolic dimensions, e.g., unknown batch size.

## Verify Export
The exported model can be loaded using [ONNXRunTime.jl](https://github.com/jw3126/ONNXRunTime.jl) and tested against the traced function `f`. This is made convenient using `ONNXExport.runtime_model`, which returns a runnable version of the traced ONNX model that can be called in the same way as `f`.
```julia
using ONNXExport, ONNXRunTime

f(x, y) = x .+ y .- 3
A = rand(Float32, 3, 4)
b = rand(Float32, 3)

model = ONNXExport.trace(f, A, b)
f_onnx = ONNXExport.runtime_model(model)

f(A, b) == f_onnx(A, b) # == true
```
`ONNXExport.trace` behaves the same as `ONNXExport.save` but does not save the model to file.

# Design
ONNXExport works by defining a custom `AbstractArray` subtype `ProbeArray` and a `Number` subtype `ProbeNumber`. These can be passed to many functions that normally accept `AbstractArray`s or `Number`s, e.g., arithmetic and linear algebra operations, neural networks, and array manipulations. Instead of performing the operations, the `Probe*` types write operators to an ONNX graph, which can later be saved to file. This enables the tracing of a Julia function with export to ONNX.

Broadcasting is also supported through the `BroadcastProbe <: Number` type. It wraps a `ProbeArray` such that the array can be passed to functions accepting `Number`s, and any operation performed is replaced with an elementwise ONNX operator.

# Support
The focus of the package has been to export models from [Lux.jl](https://lux.csail.mit.edu/stable/), where almost all built-in layers are supported. See the following lists for detailed support:
* [Julia](docs/support_julia.md)
* [Lux](docs/support_lux.md)
* [MLUtils](docs/support_mlutils.md)
* [NNlib](docs/support_nnlib.md)
* [ONNX operators](docs/support_onnx.md)

The internal and external APIs are not yet stable. There are also several limitations listed below, some of which might be solved in future versions.

## Limitations
ONNXExport cannot convert any arbitrary Julia function into ONNX, partly because of limitations in ONNXExport, but also due to limitations in ONNX itself.

### Symbolic Dimensions
ONNXExport supports symbolic dimensions, dimensions with unknown size at export, but this has not been fully tested and will likely fail for many functions. In general, unknown batch size should work but CNNs with unknown width or height might not.

### Control Flow
Due to the way ONNXExport traces Julia functions, it is not possible to capture certain control flow statements such as `if`, `for`, and `while`. These will likely result in the error `TypeError: non-boolean (ProbeNumber{Bool}) used in boolean context`. Try instead to use array operations or `ifelse`.
```julia
f1(x) = x < 0 ? 0 : x       # Does not work
f2(x) = ifelse(x < 0, 0, x) # Works
f3(x) = max(x, 0)           # Works
```

### Random
Random numbers are supported using the functions `rand_like` and `randn_like` from [MLUtils](https://juliaml.github.io/MLUtils.jl/stable/api/#Array-Constructors). Alternatively, `rand`, `randn`, `randexp`, and `bitrand` are supported if the `ProbeRNG` generator is used. Simply calling `rand` or `randn` without the `ProbeRNG` will not work, as the generated numbers will be stored as constants in the ONNX model.
```julia
using ONNXExport, MLUtils

f(x) = x * rand_like(x, 4)
ONNXExport.save("model1.onnx", f, rand(Float32, 3, 4))

rng = ProbeRNG()
g(x) = x * rand(rng, Float32, 4)
ONNXExport.save("model2.onnx", g, rand(Float32, 3, 4))
```

### Broadcasting
Broadcasting support is limited to element-wise operations, e.g., `sin.(A)`, `relu.(Wx .+ b)`, and `ifelse.(A .< 0, 0, A)`. Nested broadcasting or broadcasting over slices will likely fail.

### Immutability
ONNX tensors are immutable. Consequently, ONNXExport does not support mutating functions such as `setindex!`. Support for certain mutating functions could be made possible in the future. For example, a reoccurring pattern is:
```julia
function foo(x::AbstractArray)
    y = similar(x)
    bar!(y)
    return y
end
```
Currently, this would require a custom implementation of `foo(x::ProbeArray)`, while it might have been preferable to provide an implementation of `bar!(y::ProbeArray)` instead.

### Varargs Functions
The tracing works by overloading commonly used functions with methods taking `ProbeArray` arguments instead of `AbstractArray`s. This poses problems for functions such as `cat`, which can accept an arbitrary number of arguments. The tracing might fail if none of the first few arguments are of type `ProbeArray`.

### Type Support in ONNX Runtime
The [ONNX documentation](https://onnx.ai/onnx/index.html) specifies that many operators, such as [Add](https://onnx.ai/onnx/operators/onnx__Add.html), support all real tensor data types, e.g., `Int8` and `UInt16`. However, this does not mean that the various ONNX runtimes do (see [this issue](https://github.com/microsoft/onnxruntime/issues/19231)). A successful export does not guarantee a runnable model. `Float32`, `Int32`, and `Int64` are typically safe to use, but other types may result in ONNX Runtime errors such as `Could not find an implementation for Add(14) node with name 'Add1'`.

### Complex Numbers
Complex numbers are currently not supported. Although the ONNX specification defines the `complex64` and `complex128` tensor data types, corresponding to the Julia types `ComplexF32` and `ComplexF64`, respectively, there are no operators that support them. The existing operators that use complex numbers, e.g., [DFT](https://onnx.ai/onnx/operators/onnx__DFT.html), [STFT](https://onnx.ai/onnx/operators/onnx__STFT.html), and [ComplexMul](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#commicrosoftcomplexmul), use an interleaved representation, where the fastest changing dimension have size 2, corresponding to the real and imaginary components. In Julia, consider `A = zeros(Float32, 2, 3, 4)` instead of `B = zeros(ComplexF32, 3, 4)`, `selectdim(A, 1, 1)` instead of `real(B)`, `[1, -1] .* A` instead of `conj(B)`, etc.

### Strings
ONNX supports UTF-8 encoded strings with operators such as [RegexFullMatch](https://onnx.ai/onnx/operators/onnx__RegexFullMatch.html), [StringConcat](https://onnx.ai/onnx/operators/onnx__StringConcat.html), and [StringNormalizer](https://onnx.ai/onnx/operators/onnx__StringNormalizer.html). However, ONNXExport does currently not support strings.

### Sparse Arrays
ONNX supports sparse arrays, but [SparseToDenseMatMul](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#commicrosoftsparsetodensematmul) is the only operator using the type. Support for this in ONNXExport is put on hold until [this issue](https://github.com/microsoft/onnxruntime/issues/31730) is resolved.

### Large Models and External Data
ONNX protobuf files are limited to 2GB in size. Larger models need to store tensor data externally alongside the ONNX file. This is currently not supported, and consequently, exported models are limited to 2GB.

### Reductions, Saturation, and Overflow
The ONNX specification does not describe how certain reduction operators should handle integer overflow. Correctness of ONNX export for `sum`, `prod`, `cumsum`, `cumprod`, and similar functions is not guaranteed if overflow happens.

For example, the equivalent implementation of `sum` provided by the ONNX Runtime CPU execution provider is something akin to
```julia
function ort_sum(f, A::AbstractArray{T}) where {T}
    s = sum(f ∘ Float64, A)
    s >= typemax(T) && return typemax(T)
    s <= typemin(T) && return typemin(T)
    return T(s)
end
```
which accumulates in a `Float64` and clamps the result to `[typemin(T), typemax(T)]` (saturation). However, other runtimes, compilers, and execution providers may behave differently. The Julia function `sum` accumulates integers in an `Int`/`UInt` but executes the function `f` before casting, resulting in `sum(abs, Int32[-2147483648]) == -2147483648` while `ort_sum(abs, Int32[-2147483648]) == 2147483647`.

# Contributing
Contributions are welcome in the form of issues and PRs. Please file an issue before creating a PR unless the change is small.

# Implementation Details
The information below will mostly be useful if you intend on writing custom ONNX export code. This is currently not recommended, as the internal API of ONNXExport is not yet stable.

## ONNX Tensors and Packed Arrays
ONNX operators tend to use primitive multidimensional arrays where Julia would use arrays of structs or nested arrays. Examples of this are:
* **Arrays of complex numbers:** ONNX lets the first dimension have size two, representing the real and imaginary parts instead of using the `complex64` and `complex128` tensor data types. For example, a `Matrix{ComplexF64}` of size `(3, 4)` in Julia is represented in ONNX by the equivalent of an `Array{Float64,3}` of size `(2, 3, 4)`. See the ONNX operators [DFT](https://onnx.ai/onnx/operators/onnx__DFT.html), [STFT](https://onnx.ai/onnx/operators/onnx__STFT.html), and [ComplexMul](https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#commicrosoftcomplexmul).
* **Arrays of indices:** ONNX lets the first dimension represent an integer tuple instead of having a dedicated tensor data type. For example, a `Vector{CartesianIndex{2}}` of length 10 in Julia is represented in ONNX by the equivalent of a `Matrix{Int}` of size `(2, 10)`. See the ONNX operators [NonZero](https://onnx.ai/onnx/operators/onnx__NonZero.html), [GatherND](https://onnx.ai/onnx/operators/onnx__GatherND.html), and [ScatterND](https://onnx.ai/onnx/operators/onnx__ScatterND.html).
* **Arrays of arrays:** In Lux.jl, [recurrent layers](https://lux.csail.mit.edu/stable/api/Lux/layers#Recurrent-Layers) use a vector of arrays to represent the timesteps, while ONNX uses the slices of a multidimensional tensor. For example, a `Vector{Matrix{Float32}}` of length 10 holding matrices of size `(3, 4)` in Julia is represented in ONNX by the equivalent of an `Array{Float32,3}` of size `(3, 4, 10)`.
See the ONNX operators [RNN](https://onnx.ai/onnx/operators/onnx__RNN.html), [LSTM](https://onnx.ai/onnx/operators/onnx__LSTM.html), and [GRU](https://onnx.ai/onnx/operators/onnx__GRU.html).

To enable the mapping between Julia types and ONNX tensors, ONNXExport defines the type `PackedArray`. It subtypes `AbstractArray{T,N}` and maps its `N` dimensions to the last dimensions of a larger parent array. The first dimensions of the parent then backs the elements of type `T`, similar to `Base.ReinterpretArray`. Consider the example from above with complex numbers:
```julia-repl
julia> using ONNXExport.PackedArrays

julia> Ap = reshape(1.0:24.0, 2, 3, 4);

julia> A = PackedArray(ComplexF64, 1, Ap); # The element type ComplexF64 occupies 1 dimension of Ap.

julia> A isa AbstractMatrix{ComplexF64}
true

julia> size(A)
(3, 4)

julia> A[1, 1]
1.0 + 2.0im
```
Replace `Ap` with a `ProbeArray` and it is now possible to trace functions accepting `AbstractArray{ComplexF64}` while being backed by a `ProbeArray{Float64}`. That is, we can use the familiar types in Julia and maintain compatibility with ONNX operators.

ONNXExport defines `ProbeArrayOfArrays <: PackedArray` to handle the third use case above of nested arrays, and so far, it is only used for the reccurent Lux layers. Support for complex numbers could be added using `PackedArray` as shown, but it is not clear this would be the best solution. Support for Cartesian indices will likely be added at some point, but perhaps not until an issue is filed.

Note that ONNX does support [sequences](https://onnx.ai/onnx/api/classes.html#l-onnx-sequence-proto) of tensors. However, the performance and support across runtimes are possibly not as good as for multidimensional arrays. ONNXExport avoids sequences because of this.

## Indexing in Julia and ONNX
Julia uses [column-major order](https://en.wikipedia.org/wiki/Row-_and_column-major_order) (like Fortran and MATLAB), while ONNX uses row-major order (like C and Python/NumPy). In Julia, the leftmost index varies fastest, while in ONNX, the rightmost index varies fastest. To solve this discrepancy, we reverse the dimensions when writing Julia arrays as ONNX tensors. A Julia array of size `(row, column, batch)` is written to ONNX as a tensor of shape `(batch, column, row)`. Note that the data remains unchanged, e.g., `row` is the fastest varying dimension in both cases.

However, ONNX expects tensors in the form `(batch, row, column)` for matrix operations, so we have effectively transposed the rows and columns. The solution to this is to transpose all matrix operations.
For example, a linear layer might perform the operation
```math
y = Wx + b.
```
When converted to ONNX, this becomes
```math
y^T = x^T W^T + b^T,
```
where the transposes come for free due to the reversal of the dimensions. Importantly, we must switch the argument order in the matrix multiplication: $Wx \rightarrow x^T W^T$.

Furthermore, Julia uses one-based indexing, while ONNX uses zero-based indexing. The conversion is trivial in most cases, but care is required when indexing dimensions. Dimension `d` in Julia corresponds to dimension `ndims(A) - d` in ONNX. For example, `permutedims(A, (2, 1, 3, 4))` in Julia, i.e., permuting the two fastest varying/leftmost dimensions, will be written to ONNX as a [Transpose](https://onnx.ai/onnx/operators/onnx__Transpose.html) operator with the `perm` attribute `(0, 1, 3, 2)`, i.e., permuting the two fastest varying/rightmost dimensions.
