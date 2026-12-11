# These are needed as ProbeNumber subtypes Number and not Real. If ProbeNumber was a Real,
# we could perhaps rely on the promotion in Base.
Base.:(:)(a::Real, b::ProbeNumber) = _range(a, b)
Base.:(:)(a::ProbeNumber, b::Real) = _range(a, b)
Base.:(:)(a::ProbeNumber, b::ProbeNumber) = _range(a, b)

Base.:(:)(a::Real, b::Real, c::ProbeNumber) = _range(a, b, c)
Base.:(:)(a::Real, b::ProbeNumber, c::Real) = _range(a, b, c)
Base.:(:)(a::Real, b::ProbeNumber, c::ProbeNumber) = _range(a, b, c)
Base.:(:)(a::ProbeNumber, b::Real, c::Real) = _range(a, b, c)
Base.:(:)(a::ProbeNumber, b::Real, c::ProbeNumber) = _range(a, b, c)
Base.:(:)(a::ProbeNumber, b::ProbeNumber, c::Real) = _range(a, b, c)
Base.:(:)(a::ProbeNumber, b::ProbeNumber, c::ProbeNumber) = _range(a, b, c)

_range(start, stop) = _range(start, one(eltype(start)), stop)
function _range(start, step, stop)
    # TODO: This is ugly. Tidy up.
    T = promote_type(eltype(start), eltype(step), eltype(stop))
    @assert T <: Integer || T <: AbstractFloat "ONNX export of (:) is not supported for $T."
    offset = T <: AbstractFloat ? eps(T) * sign(step) : sign(step)
    return _range(promote(start, step, stop, offset)...)
end
function _range(
    start::ProbeNumber{T},
    step::ProbeNumber{T},
    stop::ProbeNumber{T},
    offset::ProbeNumber{T},
) where {T}
    # The stop/limit of the ONNX Range operator is exclusive, so we must add an offset.
    new_dims = (dimension_name(),)
    return onnx_op("Range", new_dims, start, stop + offset, step)
end

function Base.step(::ProbeVector)
    return error(
        "No method matching step(::ProbeVector). Note that ONNX export of the range " *
        "operator (:) does not produce an AbstractRange but rather a ProbeVector.",
    )
end

# We are not overloading Base.range because of keyword arguments and a massive number of
# methods. Maybe it would be enough to implement range(start, stop, length), or maybe it
# would be easier to implement StepRangeLen, StepRange, etc.
