@testset "Statistics" begin
    @info "Statistics"

    rng = Random.default_rng()
    Random.seed!(rng, 0)

    f1(A) = mean(A) .+ mean(A; dims=1) .+ mean(x -> x^2, (2 * A, 10 * A))
    A = rand(rng, Float32, 3, 3)

    y, y_onnx = test_function(f1, A)
    @test y_onnx ≈ y

    f2(A) = var(A) .+ var(A; dims=1)
    A = rand(rng, Float32, 3, 4)

    y, y_onnx = test_function(f2, A)
    @test y_onnx ≈ y

    f3(A) = std(A) .+ std(A; dims=1)
    A = rand(rng, Float32, 3, 4)

    y, y_onnx = test_function(f3, A)
    @test y_onnx ≈ y

    f4(A) = mean(A) + var(A) + std(A)
    A = rand(rng, Float32, 3, 4)

    y, y_onnx = test_function(f4, A)
    @test y_onnx ≈ y
end
