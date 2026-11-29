"""
    TypeInfo([name,] [T=Float32,] [dims::Tuple])
    TypeInfo([name,] [T=Float32,] dims...)

Construct an input template, indicating the name, type, and size of an ONNX input tensor.

If `name` is omitted, a generic name will be given, e.g., "input1". `T` must be a `Number`
type and defaults to `Float32`. If `dims` is omitted, the input is assumed to be a scalar,
otherwise the input corresponds to an array with the given dimensions.
"""
struct TypeInfo
    name::String
    T::Type{<:Number}
    dims::ProbeDims
    isscalar::Bool

    function TypeInfo(name::String, T::Type, dims::ProbeDims, isscalar::Bool)
        isscalar && !isempty(dims) && error("dims must be an empty tuple if isscalar=true")

        return new(name, T, dims, isscalar)
    end
end

TypeInfo(dims::ProbeDims) = TypeInfo("", Float32, dims, false)
TypeInfo(dims::ProbeDim...) = TypeInfo("", Float32, dims, isempty(dims))
TypeInfo(T::Type, dims::ProbeDims) = TypeInfo("", T, dims, false)
TypeInfo(T::Type, dims::ProbeDim...) = TypeInfo("", T, dims, isempty(dims))
TypeInfo(name::String, dims::ProbeDims) = TypeInfo(name, Float32, dims, false)
TypeInfo(name::String, dims::ProbeDim...) = TypeInfo(name, Float32, dims, isempty(dims))
TypeInfo(name::String, T::Type, dims::ProbeDims) = TypeInfo(name, T, dims, false)
TypeInfo(name::String, T::Type, dims::ProbeDim...) = TypeInfo(name, T, dims, isempty(dims))

name(ti::TypeInfo) = ti.name
Base.eltype(ti::TypeInfo) = ti.T
raw_size(ti::TypeInfo) = ti.dims
isscalar(ti::TypeInfo) = ti.isscalar

type_info(ti::TypeInfo; name=name(ti)) = TypeInfo(name, ti.T, ti.dims, ti.isscalar)
type_info(A::AbstractArray; name="") = TypeInfo(name, eltype(A), size(A))
type_info(x::Number; name="") = TypeInfo(name, typeof(x))
type_info(x::Tuple) = map(type_info, x)
function type_info(x; name="")
    return throw(ArgumentError("$(typeof(x)) cannot be converted to TypeInfo."))
end

type_info(A::ProbeArray; name=name(A)) = TypeInfo(name, eltype(A), raw_size(A))
type_info(x::ProbeNumber; name=name(x)) = TypeInfo(name, eltype(x))

function verify_specs(x::Number, spec::TypeInfo)
    typeof(x) == eltype(spec) && isscalar(spec) && return nothing
    return error("Expected value matching $spec but got a $(typeof(x)).")
end
function verify_specs(x::AbstractArray, spec::TypeInfo)
    dim_correct = mapreduce(&, size(x), raw_size(spec)) do dim, dim_spec
        return dim_spec isa Symbol || dim == dim_spec
    end
    eltype(x) == eltype(spec) && dim_correct && return nothing
    return error("Expected value matching $spec but got a $(typeof(x)) of size $(size(x)).")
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
function verify_specs(xs::Tuple, spec::TypeInfo)
    return error("Expected a value matching $spec but got a tuple of length $(length(xs)).")
end
