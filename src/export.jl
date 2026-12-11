struct Model
    input_specs::Union{AbstractSpec,Tuple}
    output_specs::Union{AbstractSpec,Tuple}
    proto::ModelProto
end

function Base.show(io::IO, model::Model)
    nin = length(flatten_tuple(model.input_specs))
    nout = length(flatten_tuple(model.output_specs))
    return print(io, Model, " with ", nin, " inputs and ", nout, " outputs")
end

"""
    ONNXExport.runtime_model(model::ONNXExport.Model; kwargs...)

Construct a callable model that uses ONNX Runtime for inference.

The returned model can be called in the same way as the original traced function, using ONNX
Runtime as inference engine. ONNXRunTime.jl must be loaded before calling this function. Any
provided keyword arguments are passed on to `ONNXRunTime.load_inference` to control
execution provider, logging, and more.

See also [`ONNXRunTime.load_inference`](https://jw3126.github.io/ONNXRunTime.jl/stable/api/#ONNXRunTime.load_inference-Tuple{AbstractString}).
"""
function runtime_model(model; kwargs...)
    return error("ONNXRunTime.jl must be loaded in order to run models.")
end

function output_name(op_type)
    return op_type * "_output"
end

function create_probe(spec::ScalarSpec)
    full_name = add_input_value(spec)
    return ProbeNumber{eltype(spec)}(full_name)
end

function create_probe(spec::ArraySpec)
    full_name = add_input_value(spec)
    return ProbeArray{eltype(spec)}(full_name, raw_size(spec))
end

function add_input_value(spec::AbstractSpec)
    fn = name(spec)
    if isempty(fn) || has_value(fn)
        fn = get_value_name("input")
    else
        add_value(fn)
    end

    ctx = GRAPH_CONTEXT[]
    vi = TensorValueInfoProto(fn, eltype(spec), reverse(raw_size(spec)))
    push!(ctx.values, vi)

    return fn
end

function trace_function(
    f::Function,
    inputs::Union{AbstractSpec,Tuple}...;
    opts::ExportOptions,
    output_names=nothing,
)
    ns = Namespace()
    return with(NAMESPACE => ns) do
        gn = get_graph_name("main_graph")
        return trace_common(
            f, inputs...; graph_name=gn, opts=opts, output_names=output_names
        )
    end
end

function trace_sub_function(
    f::Function,
    inputs::Union{AbstractSpec,Tuple}...;
    opts::ExportOptions=GRAPH_CONTEXT[].opts,
)
    gn = get_graph_name("graph")

    return with_prefix(gn) do
        return trace_common(f, inputs...; graph_name=gn, opts=opts)
    end
end

function trace_common(
    f::Function,
    inputs::Union{AbstractSpec,Tuple}...;
    graph_name,
    opts,
    output_names=nothing,
)
    verify_input_output_names(inputs, output_names)

    ctx = GraphContext(opts)

    return with(GRAPH_CONTEXT => ctx) do
        inputs = map_tuple(create_probe, inputs)

        outputs = f(inputs...)
        outputs = probe(outputs) # In case function returns constants.

        for out in flatten_tuple(outputs)
            if !isprobe(out)
                error(
                    "The traced function returned an argument of type $(typeof(out)), " *
                    "which cannot be converted to an ONNX tensor.",
                )
            end
        end

        # An output with the same name as an input or other output may cause issues on
        # runtime. Insert Identity operator as needed.
        used_names = Set{String}(name(A) for A in flatten_tuple(inputs))
        outputs = map_tuple(outputs) do output
            if name(output) ∈ used_names
                output = onnx_op("Identity", output)
            end
            push!(used_names, name(output))
            return output
        end

        ivi = collect(to_value_info.(flatten_tuple(inputs)))
        ovi = collect(to_value_info.(flatten_tuple(outputs)))

        graph = GraphProto(
            graph_name, ctx.nodes, ivi, ovi, ctx.inits; value_info=ctx.values
        )

        # Rename outputs and convert to type infos.
        if isnothing(output_names)
            output_names = ntuple(_ -> get_value_name("output"), length(ovi))
        else
            for new_name in output_names
                if has_value(new_name)
                    throw(
                        ArgumentError(
                            "The output name \"$new_name\" already exists in the graph."
                        ),
                    )
                end
            end
        end
        old_names = Tuple(vi.name for vi in ovi)
        rename_map = Dict(zip(old_names, output_names))
        if length(old_names) != length(output_names)
            throw(
                ArgumentError(
                    "The length of output_names must match the number of outputs. Got " *
                    "$(length(output_names)) names but the model has $(length(ovi)) " *
                    "outputs.",
                ),
            )
        end
        for (old_name, new_name) in zip(old_names, output_names)
            rename_value!(graph, old_name, new_name)
        end
        output_specs = map_tuple(outputs) do output
            return to_spec(output; name=rename_map[name(output)])
        end

        return graph, output_specs
    end
end

function verify_input_output_names(inputs, output_names)
    input_names = Set{String}()
    for input in flatten_tuple(inputs)
        fn = name(input)
        if isempty(fn)
            continue
        end
        if fn ∈ input_names
            error("Input argument names cannot repeat. \"$fn\" is used multiple times.")
        end
        push!(input_names, fn)
    end

    if !isnothing(output_names)
        if length(unique(output_names)) != length(output_names)
            throw(ArgumentError("output_names cannot contain duplicate entries."))
        end
        if any(isempty.(output_names))
            throw(ArgumentError("output_names cannot contain empty entires."))
        end
    end
end

"""
    trace(f::Function, inputs...; kwargs...)

Trace the function `f` called with the arguments `inputs...` and create an ONNX model.

The input arguments can be any `AbstractArray{<:Number}`, `Number`, `AbstractSpec`, or
nested tuples thereof. The element types must have a corresponding ONNX tensor data type,
which is true for most Julia `Number`s. The arguments are only used to infer the element
type and size. The values themselves are not used. Named inputs and inputs with symbolic
dimensions (dimensions of unknown size) are possible by using the `ArraySpec` and
`ScalarSpec` types.

# Arguments
- `output_names::Union{Nothing,Tuple{Vararg{String}}}=nothing`: names to assign to the
  output nodes of the graph. If `nothing`, the names default to "output1", "output2", etc.
- `opset_version::Int=21`: the version of the default ai.onnx opset to target. Later
  versions allow for newer ONNX operators and possibly better performance but may not be
  supported by certain runtimes. This argument does nothing if `opset_import` is provided.

Additional arguments passed to the created `ModelProto` (see the
[ONNX docs](https://onnx.ai/onnx/repo-docs/IR.html#models) and the
[proto file](https://github.com/onnx/onnx/blob/main/onnx/onnx.proto3#L446) for details):
- `ir_version::Integer=10`
- `opset_import::Vector{OperatorSetIdProto}=[OperatorSetIdProto("", opset_version)]`
- `producer_name::String=<set by ONNXHelper>`
- `producer_version::String<set by ONNXHelper>`
- `domain::String=""`
- `model_version::Integer=0`
- `doc_string::String=""`
- `metadata_props::Vector{StringStringEntryProto}=[]`
- `training_info::Vector{TrainingInfoProto}=[]`
- `configuration::Vector{DeviceConfigurationProto}=[]`

# Examples
```julia
using ONNXExport

f(x, y) = x .+ y .- 3
model = ONNXExport.trace(f, rand(Float32, 3, 4), rand(Float32, 3))
ONNXExport.save("model.onnx", model)
```

See also [`save`](@ref).
"""
function trace(
    f::Function,
    inputs::Union{AbstractArray{<:Number},Number,AbstractSpec,Tuple}...;
    output_names::Union{Nothing,Tuple{Vararg{String}}}=nothing,
    opset_version::Int=21,
    ir_version=10,
    opset_import=[OperatorSetIdProto("", opset_version)],
    producer_name=string(ONNXExport) * ".jl",
    producer_version=string(pkgversion(ONNXExport)),
    kwargs...,
)
    opts = ExportOptions(opset_import)

    if !has_minimum_opset(opts, "", 21)
        @warn "Targeting an opset version lower than 21 is untested and may result in an " *
            "invalid model."
    end
    lastest_ir_version = Int(ONNXHelper.Version.IR_VERSION)
    if ir_version > lastest_ir_version
        throw(
            ArgumentError(
                "The requested IR version ($ir_version) is newer than the lastest " *
                "supported version ($lastest_ir_version).",
            ),
        )
    end

    input_specs = map_tuple(to_spec, inputs)
    graph, output_specs = trace_function(f, input_specs...; opts, output_names)
    model = ModelProto(
        graph; ir_version, opset_import, producer_name, producer_version, kwargs...
    )

    # The inputs may have been renamed inside trace_function.
    input_names = nest_tuple(Tuple(vi.name for vi in graph.input), input_specs)
    input_specs = map_tuple((spec, name) -> to_spec(spec; name), input_specs, input_names)

    ONNXHelper.optimize_dead_ops!(model)

    return Model(input_specs, output_specs, model)
end

"""
    save(file_name::String, f::Function, inputs...; kwargs...)
    save(io::IO, f::Function, inputs...; kwargs...)

Trace and save a Julia function as an ONNX model.

Create an ONNX model from the function `f` called with the arguments `inputs...`, and save
it to the provide `IO` or `String` file name. See [`trace`](@ref) for details.

See also [`trace`](@ref).
"""
function save(file_name::String, f::Function, inputs...; kwargs...)
    onnx_model = trace(f, inputs...; kwargs...)
    return save(file_name, onnx_model)
end

function save(io::IO, f::Function, inputs...; kwargs...)
    onnx_model = trace(f, inputs...; kwargs...)
    return save(io, onnx_model)
end

"""
    save(file_name::String, model::Model)
    save(io::IO, model::Model)

Save a traced ONNX model to file or IO.

See also [`trace`](@ref).
"""
function save(file_name::String, model::Model)
    ONNXHelper.save(file_name, model.proto)
    return model
end

function save(io::IO, model::Model)
    ONNXHelper.save(io, model.proto)
    return model
end
