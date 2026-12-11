as_tuple(x::Tuple) = x
as_tuple(x) = (x,)

flatten_tuple(x::Tuple) = (flatten_tuple(first(x))..., flatten_tuple(Base.tail(x))...)
flatten_tuple(::Tuple{}) = ()
flatten_tuple(x) = (x,)

function nest_tuple(x::Tuple, pattern)
    x, nested = _nest_tuple(x, pattern)
    isempty(x) || throw(ArgumentError("pattern contains fewer elements than x."))
    return nested
end
function _nest_tuple(x::Tuple, pattern::Tuple)
    y = map(pattern) do n
        x, nested = _nest_tuple(x, n)
        return nested
    end
    return x, y
end
function _nest_tuple(x::Tuple, ::Any)
    isempty(x) && throw(ArgumentError("x contains fewer elements than pattern."))
    return Base.tail(x), first(x)
end

map_tuple(f, x::Tuple...) = map(y::Vararg -> map_tuple(f, y...), x...)
map_tuple(f, x...) = f(x...)

expand_tuple(i::Tuple, _) = i
expand_tuple(i, n) = ntuple(Returns(i), n)

pad_tuple(::Nothing, n) = ntuple(Returns(1), n)
pad_tuple(i::Number, n) = (i, ntuple(Returns(1), n - 1)...)
pad_tuple(itr, n) = (itr..., ntuple(Returns(1), n - length(itr))...)

function interleave_tuples(a::NTuple{N}, b::NTuple{N}) where {N}
    return ntuple(i -> isodd(i) ? a[(i + 1) ÷ 2] : b[i ÷ 2], 2 * N)
end
