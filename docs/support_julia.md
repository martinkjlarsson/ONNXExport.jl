# Supported Julia functions
The following Julia functions are supported in some capacity:

* Types: (casting in general), reinterpret
* Array operations: size, fill, reshape, vec, transpose, adjoint, permutedims, repeat, cat, hcat, vcat, hvcat, accumulate, cumprod, cumsum, dropdims, insertdims, partialsort, reverse, (:)
* Array math: +, -, *, inv
* Control flow: ifelse
* Indexing: getindex, selectdim
* Linear algebra: det, dot, I, tril, triu, norm, opnorm, normalize, kron
* Math: acosh, asin, asinh, atan, atanh, cos, cosh, exp, exp2, exp10, expm1, log, log2, log10, log1p, inv, sin, sinh, sqrt, tan, tanh, abs, sign, ~, !, ceil, floor, round, isinf, isnan, +, -, *, /, div, ^, max, min, mod, &, |, xor, <<, >>, >>>, ==, !=, >, >=, <, <=, clamp
* Reductions: unique, maximum, minimum, extrema, argmax, argmin, sum, prod, any, all, count, reduce, mapreduce
* Statistics: mean, std, stdm, var, varm
* Random: rand, randn, randexp, bitrand

## SpecialFunctions.jl extension
* Error functions: erf
