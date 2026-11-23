@testset "Recurrent" begin
    @info "Lux - Recurrent"

    rng = Random.default_rng()
    Random.seed!(rng, 0)

    model = RNNCell(4 => 6, leakyrelu)
    x = rand(rng, Float32, 4, 3)
    h = rand(rng, Float32, 6, 3)

    ((y, (ho,)), (y_onnx, (ho_onnx,))) = test_model(rng, model, (x, (h,)))
    @test y_onnx ≈ y
    @test ho_onnx ≈ ho

    model = RNNCell(4 => 6, Base.Fix2(elu, 1.5); use_bias=false, train_state=false)
    x = rand(rng, Float32, 4, 3)

    ((y, (ho,)), (y_onnx, (ho_onnx,))) = test_model(rng, model, x)
    @test y_onnx ≈ y
    @test ho_onnx ≈ ho

    model = LSTMCell(4 => 6)
    x = rand(rng, Float32, 4, 3)
    h = rand(rng, Float32, 6, 3)
    c = rand(rng, Float32, 6, 3)

    ((y, (ho, co)), (y_onnx, (ho_onnx, co_onnx))) = test_model(rng, model, (x, (h, c)))
    @test y_onnx ≈ y
    @test ho_onnx ≈ ho
    @test co_onnx ≈ co

    model = LSTMCell(4 => 6; use_bias=false, train_state=false)
    x = rand(rng, Float32, 4, 3)
    h = rand(rng, Float32, 6, 3)
    c = rand(rng, Float32, 6, 3)

    ((y, (ho, co)), (y_onnx, (ho_onnx, co_onnx))) = test_model(rng, model, x)
    @test y_onnx ≈ y
    @test ho_onnx ≈ ho
    @test co_onnx ≈ co

    model = GRUCell(4 => 6)
    x = rand(rng, Float32, 4, 3)
    h = rand(rng, Float32, 6, 3)

    ((y, (ho,)), (y_onnx, (ho_onnx,))) = test_model(rng, model, (x, (h,)))
    @test y_onnx ≈ y
    @test ho_onnx ≈ ho

    model = GRUCell(4 => 6; use_bias=false, train_state=false)
    x = rand(rng, Float32, 4, 3)
    h = rand(rng, Float32, 6, 3)

    ((y, (ho,)), (y_onnx, (ho_onnx,))) = test_model(rng, model, x)
    @test y_onnx ≈ y
    @test ho_onnx ≈ ho

    for cell in [RNNCell, LSTMCell, GRUCell]
        model = Chain(
            Recurrence(cell(4 => 6); return_sequence=true),
            Recurrence(cell(6 => 6); return_sequence=true),
            x -> stack(x; dims=2),
        )
        x = rand(rng, Float32, 4, 3, 2)

        y, y_onnx = test_model(rng, model, x)
        @test y_onnx ≈ y

        model = Chain(
            Recurrence(cell(4 => 6); return_sequence=true, ordering=TimeLastIndex()),
            Recurrence(cell(6 => 6); return_sequence=true),
            x -> stack(x; dims=3),
        )
        x = rand(rng, Float32, 4, 3, 2)

        y, y_onnx = test_model(rng, model, x)
        @test y_onnx ≈ y

        model = Chain(
            Recurrence(cell(4 => 6); return_sequence=true),
            Recurrence(cell(6 => 6); return_sequence=false),
        )
        x = (rand(Float32, 4, 3), rand(Float32, 4, 3))

        y, y_onnx = test_model(rng, model, x)
        @test y_onnx ≈ y

        model = Chain(BidirectionalRNN(cell(4 => 6)), x -> stack(x; dims=2))
        x = rand(Float32, 4, 3, 2)

        y, y_onnx = test_model(rng, model, x)
        @test y_onnx ≈ y
    end
end
