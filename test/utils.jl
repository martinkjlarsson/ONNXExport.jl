const OPSET_VERSION = 21

function test_function(f::Function, x...; evaluate=true, opset_version=OPSET_VERSION)
    # Evaluate function in Julia.
    y = f(x...)

    # Save function to ONNX.
    file_name = tempname() * ".onnx"
    opsets = [
        ONNXExport.OperatorSetIdProto("", opset_version),
        ONNXExport.OperatorSetIdProto("com.microsoft", 1),
    ]
    onnx_model = ONNXExport.save(file_name, f, x...; opset_import=opsets)
    @info "Saved model for $f at $file_name"

    if !evaluate
        return nothing
    end

    # Evaluate ONNX function.
    f_onnx = ONNXExport.runtime_model(onnx_model)
    y_onnx = f_onnx(x...)
    release(f_onnx.session)

    return y, y_onnx
end

"Replace the last dimension of multidimensional arrays with a symbolic dimension."
function make_batched(A)
    ndims(A) <= 1 && return A
    return ArraySpec(eltype(A), size(A)[1:(end - 1)]..., :N)
end

function test_model(
    rng,
    model,
    x;
    test=false,
    evaluate=true,
    opset_version=OPSET_VERSION,
    symbolic_batch=true,
)
    ps, st = Lux.setup(rng, model)
    if test
        st = Lux.testmode(st)
    end

    # Evaluate model in Julia.
    y, _ = Lux.apply(model, x, ps, st)

    # Save model to ONNX.
    file_name = tempname() * ".onnx"
    f(x) = first(Lux.apply(model, x, ps, st))
    symbolic_input = symbolic_batch ? ONNXExport.map_tuple(make_batched, x) : x
    opsets = [
        ONNXExport.OperatorSetIdProto("", opset_version),
        ONNXExport.OperatorSetIdProto("com.microsoft", 1),
    ]
    onnx_model = ONNXExport.save(file_name, f, symbolic_input; opset_import=opsets)
    @info "Saved model at $file_name"

    if !evaluate
        return nothing
    end

    # Evaluate ONNX model.
    f_onnx = ONNXExport.runtime_model(onnx_model)
    y_onnx = f_onnx(x)
    release(f_onnx.session)

    return y, y_onnx
end
