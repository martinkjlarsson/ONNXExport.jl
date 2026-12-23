const ProbeArrayOfArrays{TE,NE,N,NP} = PackedArray{ProbeArray{TE,NE},N,NE,ProbeArray{TE,NP}}
const ProbeVectorOfArrays{TE,NE,NP} = ProbeArrayOfArrays{TE,NE,1,NP}

function ProbeArrayOfArrays(eldims::Int, A::ProbeArray)
    return PackedArray(ProbeArray{eltype(A),eldims}, eldims, A)
end
ProbeVectorOfArrays(A::ProbeArray) = ProbeArrayOfArrays(ndims(A) - 1, A)

function Base.broadcasted(
    ::Base.Broadcast.DefaultArrayStyle, ::Any, As::ProbeArrayOfArrays...
)
    return throw(ArgumentError("Broadcasted ProbeArrayOfArrays is invalid $(As)."))
end

function Base.broadcasted(
    ::Base.Broadcast.DefaultArrayStyle,
    f,
    A1::ProbeArrayOfArrays{TE,NE,N,NP},
    As::ProbeArrayOfArrays{TE,NE,N,NP}...,
) where {TE,NE,N,NP}
    if f ∉ (vcat, hcat, +, -)
        @warn "Broadcasting over ProbeArrayOfArrays delegates to the parent ProbeArray. " *
            "This will fail for many functions. Correctness of ONNX export is not " *
            "guaranteed."
    end
    return ProbeArrayOfArrays(NE, f((parent(A) for A in (A1, As...))...))
end

name(A::ProbeArrayOfArrays) = name(parent(A))
isprobe(::Type{<:ProbeArrayOfArrays}) = true

probe(A::ProbeArrayOfArrays, ::String="") = A
function probe(
    array::AbstractArray{A}, name::String="data"
) where {A<:AbstractArray{<:Number}}
    @show typeof(array)
    @show array

    @assert !isprobe(array) "Probe types should implement no-op probe methods"
    check_probe(eltype(array))
    check_probe(eltype(A))

    packed = stack(array)

    ctx = GRAPH_CONTEXT[]
    fn = get_value_name(name)
    tensor = TensorProto(packed; name=fn)
    push!(ctx.inits, tensor)

    TE = eltype(packed)
    N = ndims(array)
    NE = ndims(packed) - N

    parent_array = ProbeArray{TE}(fn, size(packed))
    return ProbeArrayOfArrays(NE, parent_array)
end

function to_value_info(::ProbeArrayOfArrays)
    return error(
        "ProbeArrayOfArrays cannot be used as an input or output to traced functions. " *
        "Ensure the inputs and outputs are numbers or unnested arrays. Stack any nested " *
        "array into a single multidimensional array.",
    )
end
