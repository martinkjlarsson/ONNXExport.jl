function Statistics.mean(A::ProbeArray; dims=:)
    return _reduce("ReduceMean", A, dims)
end
function Statistics.mean(f, A::ProbeArray; dims=:)
    return mean(f.(A); dims=dims)
end

# Statistics.jl defines mean(itr) = mean(identity, itr).
Statistics.mean(f, itr::AbstractVector{<:ProbeArray}) = _mean(f.(itr))
Statistics.mean(f, itr::ExactlyOne{ProbeArray,Any}) = _mean(f.(itr))
function _mean(itr)
    isempty(itr) && error("Cannot reduce over empty collection")
    itr = probe(itr)
    T = float(promote_type(eltype.(itr)...))
    itr = map(v -> convert(ProbeArray{T}, v), itr)
    return onnx_op("Mean", itr...)
end

function Statistics.var(A::ProbeArray; corrected::Bool=true, mean=nothing, dims=:)
    if isnothing(mean)
        mean = Statistics.mean(A; dims)
    end

    return varm(A, mean; corrected, dims)
end

function Statistics.varm(A::ProbeArray, m::AbstractArray; corrected::Bool=true, dims=:)
    return _varm(A, m; corrected, dims)
end

function Statistics.varm(A::ProbeArray, m; corrected::Bool=true, dims=:)
    return _varm(A, m; corrected, dims)
end

function _varm(A::ProbeArray, m; corrected::Bool=true, dims=:)
    N = dims === (:) ? length(A) : prod(size(A, d) for d in dims)
    var = sum(abs2, A .- m; dims) ./ (N - corrected)

    return var
end

function Statistics.std(A::ProbeArray; corrected::Bool=true, mean=nothing, dims=:)
    return sqrt.(var(A; corrected, mean, dims))
end

function Statistics.stdm(A::ProbeArray, m::AbstractArray; corrected::Bool=true, dims=:)
    return sqrt.(varm(A, m; corrected, dims))
end
