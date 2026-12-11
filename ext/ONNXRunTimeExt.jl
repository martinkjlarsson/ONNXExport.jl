module ONNXRunTimeExt

using ONNXExport, ONNXRunTime

struct RuntimeModel
    input_specs::Union{AbstractSpec,Tuple}
    output_specs::Union{AbstractSpec,Tuple}
    session::InferenceSession
end

function Base.show(io::IO, model::RuntimeModel)
    nin = length(ONNXExport.flatten_tuple(model.input_specs))
    nout = length(ONNXExport.flatten_tuple(model.output_specs))
    return print(io, RuntimeModel, " with ", nin, " inputs and ", nout, " outputs")
end

function ONNXExport.runtime_model(model::ONNXExport.Model; kwargs...)
    # Save model to file as ONNXRunTime cannot load from an array.
    file_name = tempname() * ".onnx"
    ONNXExport.save(file_name, model)

    # Load model for inference.
    session = load_inference(file_name; reverse_dims=false, kwargs...)

    # Verify input and output names.
    onnx_input_names = Tuple(ONNXRunTime.input_names(session))
    onnx_output_names = Tuple(ONNXRunTime.output_names(session))

    flat_input_specs = ONNXExport.flatten_tuple(model.input_specs)
    flat_output_specs = ONNXExport.flatten_tuple(model.output_specs)
    input_names = ONNXExport.name.(flat_input_specs)
    output_names = ONNXExport.name.(flat_output_specs)

    @assert input_names == onnx_input_names
    @assert output_names == onnx_output_names

    return RuntimeModel(model.input_specs, model.output_specs, session)
end

function (model::RuntimeModel)(inputs...)
    # TODO: These error messages could be more informative.
    ONNXExport.verify_specs(inputs, model.input_specs)

    input_names = ONNXRunTime.input_names(model.session)
    output_names = ONNXRunTime.output_names(model.session)

    flat_inputs = ONNXExport.flatten_tuple(inputs)
    prepared_inputs = prepare_input.(flat_inputs)

    input_dict = Dict(zip(input_names, prepared_inputs))
    output_dict = model.session(input_dict)
    actual_output_names = keys(output_dict)
    flat_outputs = Tuple(values(output_dict))

    @assert length(output_names) == length(flat_outputs)
    @assert all(output_names .== actual_output_names)

    outputs = ONNXExport.nest_tuple(flat_outputs, model.output_specs)
    prepared_outputs = ONNXExport.map_tuple(prepare_output, outputs, model.output_specs)

    # TODO: These error messages could be more informative.
    ONNXExport.verify_specs(prepared_outputs, model.output_specs)

    return prepared_outputs
end

prepare_input(A::AbstractArray) = A
prepare_input(scalar::Number) = fill(scalar)

prepare_output(A::AbstractArray, ::ArraySpec) = A
function prepare_output(A::AbstractArray, ::ScalarSpec)
    if ndims(A) != 0
        error("Output \"$(name(ti))\" has size $(size(A)) but expected a scalar.")
    end
    return A[]
end

end
