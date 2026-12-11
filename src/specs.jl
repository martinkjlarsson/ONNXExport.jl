abstract type AbstractSpec end

"""
    ArraySpec([T=Float32,] dims::Tuple; name="")
    ArraySpec([T=Float32,] dims...; name="")

Construct a specification for a Julia array backed by an ONNX tensor.

The element type `T` must be a `Number` and defaults to `Float32`. `dims` is a collection of
`Int`s or `Symbol`s, indicating the known and symbolic array dimensions. If `name` is an
empty string, a generic name will typically be given, e.g., "input1" for model inputs.
"""
struct ArraySpec <: AbstractSpec
    name::String
    T::Type{<:Number}
    dims::ProbeDims
end
ArraySpec(T::Type, dims::ProbeDims; name="") = ArraySpec(name, T, dims)
ArraySpec(T::Type, dims::ProbeDim...; name="") = ArraySpec(T, dims; name)
ArraySpec(dims::ProbeDims; name="") = ArraySpec(Float32, dims; name)
ArraySpec(dims::ProbeDim...; name="") = ArraySpec(Float32, dims; name)

name(spec::ArraySpec) = spec.name
Base.eltype(spec::ArraySpec) = spec.T
raw_size(spec::ArraySpec) = spec.dims

to_spec(A::AbstractArray; name="") = ArraySpec(eltype(A), size(A); name)
to_spec(spec::ArraySpec; name=name(spec)) = ArraySpec(eltype(spec), raw_size(spec); name)
to_spec(A::ProbeArray; name=name(A)) = ArraySpec(eltype(A), raw_size(A); name)

"""
    ScalarSpec([T=Float32]; name="")

Construct a specification for a Julia scalar backed by an ONNX tensor.

The element type `T` must be a `Number` and defaults to `Float32`. If `name` is an empty
string, a generic name will typically be given, e.g., "input1" for model inputs.
"""
struct ScalarSpec <: AbstractSpec
    name::String
    T::Type{<:Number}
end
ScalarSpec(T::Type; name="") = ScalarSpec(name, T)
ScalarSpec(; name="") = ScalarSpec(Float32; name)

name(spec::ScalarSpec) = spec.name
Base.eltype(spec::ScalarSpec) = spec.T
raw_size(::ScalarSpec) = ()

to_spec(x::Number; name="") = ScalarSpec(typeof(x); name)
to_spec(spec::ScalarSpec; name=name(spec)) = ScalarSpec(eltype(spec); name)
to_spec(x::ProbeNumber; name=name(x)) = ScalarSpec(eltype(x); name)

function to_spec(x; name="")
    return throw(
        ArgumentError(
            "$(typeof(x)) cannot be converted to an AbstractSpec. Note that inputs to " *
            "and outputs from models must be AbstractArrays or Numbers.",
        ),
    )
end

function verify_specs(x::Number, spec::ScalarSpec)
    typeof(x) == eltype(spec) && return nothing
    return error("Expected value matching $spec but got a $(typeof(x)).")
end
function verify_specs(x::AbstractArray, spec::ArraySpec)
    dim_correct = mapreduce(&, size(x), raw_size(spec)) do dim, dim_spec
        return dim_spec isa Symbol || dim == dim_spec
    end
    eltype(x) == eltype(spec) && dim_correct && return nothing
    return error("Expected value matching $spec but got a $(typeof(x)) of size $(size(x)).")
end
function verify_specs(x::Any, spec::AbstractSpec)
    return error("Expected a value matching $spec but got a $(typeof(x)).")
end
function verify_specs(xs::Tuple, specs::Tuple)
    if length(xs) != length(specs)
        error("Expected tuple of length $(length(specs)) but got $(length(xs)).")
    end
    for (x, spec) in zip(xs, specs)
        verify_specs(x, spec)
    end
end
function verify_specs(x::Any, specs::Tuple)
    return error("Expected tuple of length $(length(specs)) but got a $(typeof(x)).")
end
function verify_specs(xs::Tuple, spec::AbstractSpec)
    return error("Expected a value matching $spec but got a tuple of length $(length(xs)).")
end

# Compatibility with TypeInfo. This will be removed in future versions.
function TypeInfo(name::String, T::Type, dims::ProbeDims, isscalar::Bool)
    Base.depwarn(
        "TypeInfo will be deprecated in future versions and has been replaced by " *
        "ArraySpec and ScalarSpec.",
        :TypeInfo,
    )
    isscalar && !isempty(dims) && error("dims must be an empty tuple if isscalar=true")
    return isscalar ? ScalarSpec(T; name) : ArraySpec(T, dims; name)
end
TypeInfo(dims::ProbeDims) = TypeInfo("", Float32, dims, false)
TypeInfo(dims::ProbeDim...) = TypeInfo("", Float32, dims, isempty(dims))
TypeInfo(T::Type, dims::ProbeDims) = TypeInfo("", T, dims, false)
TypeInfo(T::Type, dims::ProbeDim...) = TypeInfo("", T, dims, isempty(dims))
TypeInfo(name::String, dims::ProbeDims) = TypeInfo(name, Float32, dims, false)
TypeInfo(name::String, dims::ProbeDim...) = TypeInfo(name, Float32, dims, isempty(dims))
TypeInfo(name::String, T::Type, dims::ProbeDims) = TypeInfo(name, T, dims, false)
TypeInfo(name::String, T::Type, dims::ProbeDim...) = TypeInfo(name, T, dims, isempty(dims))
