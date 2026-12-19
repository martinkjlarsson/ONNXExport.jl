module PackedArrays

export PackedArray, PackedMatrix, PackedVector, eldims

"""
    PackedArray(::Type{T}, eldims::Int, parent::A) where {T,A<:AbstractArray}

Construct a `PackedArray` with elements of type `T` backed by the `parent` array.

The constructed array represents an `AbstractArray{T,N}`, where its `N` dimensions map to
the last dimensions of `parent::AbstractArray{TP,NP}`. The first `eldims == NP - N`
dimensions of `parent` is backing the element type `T`. `T` is typically a composite type
comprising elements of type `TP`, e.g., `Complex{TP}`, `CartesianIndex`, or `Matrix{TP}`.
"""
struct PackedArray{T,N,NE,A<:AbstractArray} <: AbstractArray{T,N}
    parent::A

    function PackedArray(::Type{T}, eldims::Int, parent::A) where {T,A<:AbstractArray}
        @assert 1 <= eldims <= ndims(A) "The element type must occupy at least one and " *
            "at most all of the parent dimensions."
        return new{T,ndims(A) - eldims,eldims,A}(parent)
    end
end

const PackedScalar{T,NE,A} = PackedArray{T,0,NE,A}
const PackedVector{T,NE,A} = PackedArray{T,1,NE,A}
const PackedMatrix{T,NE,A} = PackedArray{T,2,NE,A}

"Determine the number of dimensions occupied by the elements of the PackedArray."
eldims(A::PackedArray) = eldims(typeof(A))
eldims(::Type{<:PackedArray{T,N,NE}}) where {T,N,NE} = NE

Base.parent(A::PackedArray) = A.parent

function Base.show(io::IO, A::PackedArray)
    print(io, PackedArray, "(", eltype(A), ", ", eldims(A), ", ", parent(A), ")")
    return nothing
end
Base.show(io::IO, ::MIME"text/plain", A::PackedArray) = show(io, A)

Base.size(A::PackedArray) = ntuple(dim -> size(A, dim), ndims(A))
Base.size(A::PackedArray, dim) = size(A, Int(dim))
Base.size(A::PackedArray, dim::Int) = size(A.parent, dim + eldims(A))

Base.length(A::PackedArray) = prod(size(A.parent)[(eldims(A) + 1):end])

function Base.reinterpret(::Type{S}, A::PackedArray) where {S}
    @assert S == eltype(A.parent)
    elsize = prod(size(A.parent)[1:(eldims(A) + 1)])
    return reshape(A.parent, (elsize, size(A)[(eldims(A) + 1):end]...))
end
function Base.reinterpret(::typeof(reshape), ::Type{S}, A::PackedArray) where {S}
    @assert S == eltype(A.parent)
    return A.parent
end

Base.dropdims(A::PackedArray; dims) = _dropdims(A, dims)
_dropdims(A::PackedArray, dims::Integer) = _dropdims(A, (Int(dims),))
function _dropdims(A::PackedArray{T,N,NE}, dims::Dims{M}) where {T,N,NE,M}
    dims_parent = Tuple(dim + NE for dim in dims)
    return PackedArray(T, NE, dropdims(A.parent; dims=dims_parent))
end

if VERSION >= v"1.12"
    Base.insertdims(A::PackedArray; dims) = _insertdims(A, dims)
    _insertdims(A::PackedArray, dims::Integer) = _insertdims(A, (Int(dims),))
    function _insertdims(A::PackedArray{T,N,NE}, dims::Dims{M}) where {T,N,NE,M}
        dims_parent = Tuple(dim + NE for dim in dims)
        return PackedArray(T, NE, insertdims(A.parent; dims=dims_parent))
    end
end

function Base.permutedims(A::PackedArray{T,N,NE}, perm) where {T,N,NE}
    perm_parent = (1:NE..., (dim + NE for dim in perm)...)
    return PackedArray(T, NE, permutedims(A.parent, perm_parent))
end

Base.PermutedDimsArray(A::PackedArray, perm::NTuple{N,Int}) where {N} = permutedims(A, perm)

function Base.reshape(A::PackedArray{T,N,NE}, dims::Tuple{Vararg{Any}}) where {T,N,NE}
    dims_parent = (ntuple(dim -> size(A.parent, dim), NE)..., dims...)
    return PackedArray(T, NE, reshape(A.parent, dims_parent))
end
Base.reshape(A::PackedArray, dims::Vararg{Any}) = reshape(A, dims)

Base.vec(x::PackedScalar) = reshape(x, 1)
Base.vec(v::PackedVector) = v
Base.vec(A::PackedMatrix) = reshape(A, :)

Base.repeat(A::PackedArray, counts...) = repeat(A; outer=counts)
function Base.repeat(A::PackedArray{T,N,NE}; inner=nothing, outer=nothing) where {T,N,NE}
    repeat_dims(dims) = (ntuple(Returns(1), NE)..., Tuple(dims)...)
    if isnothing(inner)
        B = isnothing(outer) ? repeat(A.parent) : repeat(A.parent; outer=repeat_dims(outer))
    elseif isnothing(outer)
        B = repeat(A.parent; inner=repeat_dims(inner))
    else
        B = repeat(A.parent; inner=repeat_dims(inner), outer=repeat_dims(outer))
    end
    return PackedArray(T, NE, B)
end

function Base.reverse(A::PackedArray{T,N,NE}; dims=:) where {T,N,NE}
    if dims === (:)
        dims_parent = (NE + 1):(NE + N)
    else
        dims = dims isa Integer ? (Int(dims),) : Tuple(dims)
        dims_parent = Tuple(dim + NE for dim in dims)
    end
    return PackedArray(T, NE, reverse(A.parent; dims=dims_parent))
end

Base.vcat(As::PackedArray...) = _cat(1, As...)
Base.hcat(As::PackedArray...) = _cat(2, As...)
Base.cat(As::PackedArray...; dims) = _cat(dims, As...)
_cat(::Val{dims}, As...) where {dims} = _cat(dims, As...)
function _cat(::Any, As::PackedArray...)
    isempty(As) && return throw(ArgumentError("Cannot concatenate zero PackedArrays."))
    return throw(
        ArgumentError(
            "Cannot concatenate PackedArrays with different element types or element " *
            "dimensions; got element types $(eltype.(As)) and eldims $(eldims.(As)).",
        ),
    )
end
function _cat(
    dims, A::PackedArray{T,<:Any,NE}, As::PackedArray{T,<:Any,NE}...
) where {T,NE}
    if dims isa Integer
        dims_parent = Int(dims) + NE
    else
        dims_parent = Tuple(dim + NE for dim in dims)
    end
    B = cat(A.parent, (X.parent for X in As)...; dims=dims_parent)

    return PackedArray(T, NE, B)
end

function Base.stack(
    A::PackedArray{<:AbstractArray{TE,NE},N,NE,<:AbstractArray{TE,NP}};
    dims::Union{Colon,Integer}=:,
) where {N,TE,NE,NP}
    dims === (:) && return A.parent

    dims = Int(dims)
    if !(1 <= dims <= NE + 1)
        throw(ArgumentError("cannot stack slices ndims(x) = $NE along dims = $dims"))
    end

    B = N == 1 ? A.parent : reshape(A.parent, (size(A.parent)[1:NE]..., length(A)))
    dims == NE + 1 && return B

    perm = ntuple(i -> i < dims ? i : (i == dims ? NE + 1 : i - 1), NE + 1)
    return permutedims(B, perm)
end

# TODO: Implement linear indexing with I::AbstractArray and more.
Base.getindex(A::PackedArray, ::Colon) = vec(A)
Base.getindex(A::PackedVector, I::Union{Number,AbstractVector}) = _getindex(A, I)
Base.getindex(A::PackedArray, I, J...) = _getindex(A, I, J...)
Base.getindex(A::PackedVector, I::AbstractVector{Bool}) = _getindexbool(A, I)
Base.getindex(A::PackedArray, I::AbstractVector{Bool}) = _getindexbool(A, I)
Base.getindex(A::PackedArray, I::AbstractArray{Bool}) = _getindexbool(A, I)
function _getindexbool(A::PackedArray{T,N,NE}, I::AbstractArray{Bool}) where {T,N,NE}
    eldims = ntuple(i -> size(A.parent, i), NE)
    I = vec(I)
    I = repeat(I; inner=prod(eldims))
    B = getindex(A.parent, I)
    B = reshape(B, (eldims..., :))
    return PackedArray(T, NE, B)
end
function _getindex(A::PackedArray{T,N,NE}, I...) where {T,N,NE}
    I_parent = (ntuple(Returns(:), NE)..., I...)
    B = getindex(A.parent, I_parent...)
    if ndims(B) == NE
        if B isa T
            return B
        elseif isbitstype(T)
            return only(reinterpret(T, B))
        else
            error("Indexing a single scalar of type $T is not supported.")
        end
    else
        return PackedArray(T, NE, B)
    end
end

function Base.selectdim(A::PackedArray{T,N,NE}, dim::Integer, i) where {T,N,NE}
    B = selectdim(A.parent, dim + NE, i)
    return PackedArray(T, NE, B)
end
end
