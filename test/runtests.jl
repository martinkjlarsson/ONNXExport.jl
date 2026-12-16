using ParallelTestRunner

const TEST_DIR = @__DIR__

const INIT_CODE = quote
    using Aqua
    using BFloat16s
    using FFTW
    using JET
    using LinearAlgebra
    using Logging
    using Lux
    using MLUtils
    using Microfloats
    using NNlib
    using ONNXExport
    using ONNXRunTime
    using Random
    using SpecialFunctions
    using Statistics
    using Test

    include(joinpath($TEST_DIR, "utils.jl"))
end

const TEST_SUITE = Dict(
    "Quality Assurance" => quote
        @testset "Quality Assurance" begin
            Aqua.test_all(
                ONNXExport;
                stale_deps=(; ignore=[:ScopedValues]),
                ambiguities=(;
                    exclude=[
                        Base.:*,
                        Base.:+,
                        Base.:-,
                        Base.vcat,
                        Base.hcat,
                        Base.cat,
                        Base.hvcat,
                        Base.Broadcast.BroadcastStyle,
                        Base.:^,
                        Base.clamp,
                        Base.getindex,
                        Base.reshape,
                        Base.round,
                        Base.selectdim,
                        ONNXExport.BroadcastProbe,
                        ONNXExport.PackedArrays._cat,
                    ],
                ),
            )
            JET.test_package(
                ONNXExport;
                target_modules=(ONNXExport,),
            )
        end
    end,
    "Base" => quote
        @testset "Base" begin
            include(joinpath($TEST_DIR, "base.jl"))
            include(joinpath($TEST_DIR, "linearalgebra.jl"))
        end
    end,
    "Lux" => quote
        @testset "Lux" begin
            include(joinpath($TEST_DIR, "lux/attention.jl"))
            include(joinpath($TEST_DIR, "lux/containers.jl"))
            include(joinpath($TEST_DIR, "lux/conv.jl"))
            include(joinpath($TEST_DIR, "lux/dropout.jl"))
            include(joinpath($TEST_DIR, "lux/embedding.jl"))
            include(joinpath($TEST_DIR, "lux/helpers.jl"))
            include(joinpath($TEST_DIR, "lux/linear.jl"))
            include(joinpath($TEST_DIR, "lux/luxlib.jl"))
            include(joinpath($TEST_DIR, "lux/normalization.jl"))
            include(joinpath($TEST_DIR, "lux/pooling.jl"))
            include(joinpath($TEST_DIR, "lux/recurrent.jl"))
            include(joinpath($TEST_DIR, "lux/upsampling.jl"))
        end
    end,
    "MLUtils" => quote
        @testset "MLUtils" begin
            include(joinpath($TEST_DIR, "mlutils/array_constructors.jl"))
            include(joinpath($TEST_DIR, "mlutils/operations.jl"))
        end
    end,
    "NNlib" => quote
        @testset "NNlib" begin
            include(joinpath($TEST_DIR, "nnlib/activation.jl"))
            include(joinpath($TEST_DIR, "nnlib/audio.jl"))
            include(joinpath($TEST_DIR, "nnlib/batched.jl"))
            include(joinpath($TEST_DIR, "nnlib/convolution.jl"))
            include(joinpath($TEST_DIR, "nnlib/functions.jl"))
            include(joinpath($TEST_DIR, "nnlib/gather_scatter.jl"))
            include(joinpath($TEST_DIR, "nnlib/padding.jl"))
            include(joinpath($TEST_DIR, "nnlib/rotation.jl"))
            include(joinpath($TEST_DIR, "nnlib/sampling.jl"))
            include(joinpath($TEST_DIR, "nnlib/upsampling.jl"))
        end
    end,
    "SpecialFunctions" => quote
        @testset "SpecialFunctions" begin
            include(joinpath($TEST_DIR, "special_functions/erf.jl"))
        end
    end
)

runtests(
    @__MODULE__,
    ARGS;
    testsuite=TEST_SUITE,
    init_code=INIT_CODE,
    serial=["Quality Assurance"],
)
