ONNXExport.recurrent_act_attr(::typeof(relu)) = ("Relu", NaN32, NaN32)
ONNXExport.recurrent_act_attr(::typeof(tanh)) = ("Tanh", NaN32, NaN32)
ONNXExport.recurrent_act_attr(::typeof(tanh_fast)) = ("Tanh", NaN32, NaN32)
ONNXExport.recurrent_act_attr(::typeof(sigmoid)) = ("Sigmoid", NaN32, NaN32)
ONNXExport.recurrent_act_attr(::typeof(sigmoid_fast)) = ("Sigmoid", NaN32, NaN32)
ONNXExport.recurrent_act_attr(::typeof(identity)) = ("Affine", 1.0f0, 0.0f0)
ONNXExport.recurrent_act_attr(::typeof(leakyrelu)) = ("LeakyRelu", 0.01f0, NaN32)
ONNXExport.recurrent_act_attr(::typeof(trelu)) = ("ThresholdedRelu", 1.0f0, NaN32)
ONNXExport.recurrent_act_attr(::typeof(hardsigmoid)) = ("HardSigmoid", 1.0f0 / 6.0f0, 0.5f0)
ONNXExport.recurrent_act_attr(::typeof(celu)) = ("Elu", 1.0f0, NaN32)
ONNXExport.recurrent_act_attr(::typeof(elu)) = ("Elu", 1.0f0, NaN32)
ONNXExport.recurrent_act_attr(::typeof(softsign)) = ("Softsign", NaN32, NaN32)
ONNXExport.recurrent_act_attr(::typeof(softplus)) = ("Softplus", NaN32, NaN32)
function ONNXExport.recurrent_act_attr(act::Base.Fix2{typeof(leakyrelu)})
    return ("LeakyRelu", Float32(act.x), NaN32)
end
function ONNXExport.recurrent_act_attr(act::Base.Fix2{typeof(trelu)})
    return ("ThresholdedRelu", Float32(act.x), NaN32)
end
ONNXExport.recurrent_act_attr(act::Base.Fix2{typeof(elu)}) = ("Elu", Float32(act.x), NaN32)

function init_hidden_state(rnn, x, ps, st)
    if dynamic(rnn.train_state)
        hidden_state = repeat(probe(ps.hidden_state), 1, size(x, 2))
    elseif rnn.init_state ∈ (zeros16, zeros32, zeros64)
        hidden_state = nothing # Defaults to zeros in ONNX.
    elseif raw_size(x, 2) isa Int
        # This will most likely fail for symbolic dimensions unless init_state is adapted
        # for ONNX export. We avoid stranger errors by throwing in the else branch.
        rng = replicate(st.rng)
        hidden_state = rnn.init_state(rng, rnn.out_dims, size(x, 2))
        st = merge(st, (; rng))
    else
        error(
            "ONNX export of reccurent layers require init_state ∈ " *
            "(zeros16, zeros32, zeros64) when train_state = false, no explicit hidden " *
            "state is provided, and x has a symbolic batch size. Feel free to file an " *
            "issue if this is a problem.",
        )
    end
    return hidden_state, st
end

function init_memory(rnn, x, ps, st)
    if dynamic(rnn.train_memory)
        memory = repeat(probe(ps.memory), 1, size(x, 2))
    elseif rnn.init_memory ∈ (zeros16, zeros32, zeros64)
        memory = nothing # Defaults to zeros in ONNX.
    elseif raw_size(x, 2) isa Int
        # This will most likely fail for symbolic dimensions unless init_memory is adapted
        # for ONNX export. We avoid stranger errors by throwing in the else branch.
        rng = replicate(st.rng)
        memory = rnn.init_memory(rng, rnn.out_dims, size(x, 2))
        st = merge(st, (; rng))
    else
        error(
            "ONNX export of reccurent layers require init_memory ∈ " *
            "(zeros16, zeros32, zeros64) when train_memory = false, no explicit memory " *
            "is provided, and x has a symbolic batch size. Feel free to file an issue if " *
            "this is a problem.",
        )
    end
    return memory, st
end

function (rnn::RNNCell)(x::ProbeMatrix, ps, st::NamedTuple)
    return _rnn(rnn, x, nothing, ps, st)
end

const _RNNCellInputType = Tuple{<:ProbeMatrix,Tuple{<:AbstractMatrix}}

function (rnn::RNNCell)((x, (hidden_state,))::_RNNCellInputType, ps, st::NamedTuple)
    return _rnn(rnn, x, hidden_state, ps, st)
end

function _rnn(rnn, x, hidden_state, ps, st; return_sequence=false)
    @assert ndims(x) == 2 || ndims(x) == 3

    # Add sequence dimension and initialize carry.
    if ndims(x) == 2
        x = unsqueeze(x, 3)
    end
    if isnothing(hidden_state)
        hidden_state, st = init_hidden_state(rnn, x, ps, st)
    end
    if !isnothing(hidden_state)
        hidden_state = unsqueeze(hidden_state, 3)
    end

    # If the activation function is not supported in ONNX, we replace it with identity and
    # apply it explicitly afterwards. This obviously does not work for sequences.
    act_triple = ONNXExport.recurrent_act_attr(rnn.activation)
    act_unsupported = isnothing(act_triple)
    if act_unsupported
        if raw_size(x, 3) == 1
            act_name, act_alpha, act_beta = ONNXExport.recurrent_act_attr(identity)
        else
            error(
                "ONNX export of Recurrence does not support the activation function " *
                "$(rnn.activation). See the documentation of the ONNX RNN operator and " *
                "the docstring for ONNXExport.recurrent_act_attr to determine whether " *
                "support could be added.",
            )
        end
    else
        act_name::String, act_alpha::Float32, act_beta::Float32 = act_triple
    end

    attr = (
        activation_alpha=[act_alpha],
        activation_beta=[act_beta],
        activations=[act_name],
        hidden_size=rnn.out_dims,
    )

    w = probe(unsqueeze(ps.weight_ih', 3), "W")
    r = probe(unsqueeze(ps.weight_hh', 3), "R")
    if Lux.has_bias(rnn)
        b = probe(unsqueeze(vcat(ps.bias_ih, ps.bias_hh), 2), "B")
    else
        b = probe(nothing)
    end
    sequence_lens = probe(nothing)
    initial_h = probe(hidden_state, "initial_h")

    if return_sequence
        y = value_info(
            eltype(x),
            (rnn.out_dims, raw_size(x, 2), 1, raw_size(x, 3)),
            ONNXExport.output_name("RNN"),
        )
        onnx_op("RNN", (x, w, r, b, sequence_lens, initial_h), (y,); attr=attr)

        if act_unsupported
            y = rnn.activation(y)
        end

        # Drop num_directions dimension.
        y = dropdims(y; dims=3)

        return (ProbeVectorOfArrays(y), nothing), st
    else
        y = probe(nothing)
        y_h = value_info(
            eltype(x), (rnn.out_dims, raw_size(x, 2), 1), ONNXExport.output_name("RNN")
        )
        onnx_op("RNN", (x, w, r, b, sequence_lens, initial_h), (y, y_h); attr=attr)

        if act_unsupported
            y_h = rnn.activation(y_h)
        end

        # Drop num_directions dimension.
        y_h = dropdims(y_h; dims=3)

        return (y_h, (y_h,)), st
    end
end

function (lstm::LSTMCell)(x::ProbeMatrix, ps, st::NamedTuple)
    return _lstm(lstm, x, nothing, nothing, ps, st)
end

const _LSTMCellInputType = Tuple{<:ProbeMatrix,Tuple{<:AbstractMatrix,<:AbstractMatrix}}

function (lstm::LSTMCell)(
    (x, (hidden_state, memory))::_LSTMCellInputType, ps, st::NamedTuple
)
    return _lstm(lstm, x, hidden_state, memory, ps, st)
end

"Reorder the rows of W from the Lux ifco to the ONNX iofc order."
function lstm_reorder(W)
    n = size(W, 1) ÷ 4
    Wi = selectdim(W, 1, (1:n))
    Wf = selectdim(W, 1, (1:n) .+ n)
    Wc = selectdim(W, 1, (1:n) .+ 2 * n)
    Wo = selectdim(W, 1, (1:n) .+ 3 * n)

    return vcat(Wi, Wo, Wf, Wc)
end

function _lstm(lstm, x, hidden_state, memory, ps, st; return_sequence=false)
    @assert ndims(x) == 2 || ndims(x) == 3

    # Add sequence dimension and initialize carry.
    if ndims(x) == 2
        x = unsqueeze(x, 3)
    end
    if isnothing(hidden_state)
        hidden_state, st = init_hidden_state(lstm, x, ps, st)
    end
    if !isnothing(hidden_state)
        hidden_state = unsqueeze(hidden_state, 3)
    end
    if isnothing(memory)
        memory, st = init_memory(lstm, x, ps, st)
    end
    if !isnothing(memory)
        memory = unsqueeze(memory, 3)
    end

    attr = (hidden_size=lstm.out_dims,)

    w = probe(unsqueeze(lstm_reorder(ps.weight_ih)', 3), "W")
    r = probe(unsqueeze(lstm_reorder(ps.weight_hh)', 3), "R")
    if Lux.has_bias(lstm)
        bias_ih = lstm_reorder(ps.bias_ih)
        bias_hh = lstm_reorder(ps.bias_hh)
        b = probe(unsqueeze(vcat(bias_ih, bias_hh), 2), "B")
    else
        b = probe(nothing)
    end
    sequence_lens = probe(nothing)
    initial_h = probe(hidden_state, "initial_h")
    initial_c = probe(memory, "initial_c")

    if return_sequence
        y = value_info(
            eltype(x),
            (lstm.out_dims, raw_size(x, 2), 1, raw_size(x, 3)),
            ONNXExport.output_name("LSTM"),
        )
        onnx_op("LSTM", (x, w, r, b, sequence_lens, initial_h, initial_c), (y,); attr=attr)

        # Drop num_directions dimension.
        y = dropdims(y; dims=3)

        return (ProbeVectorOfArrays(y), nothing), st
    else
        y = probe(nothing)
        y_h = value_info(
            eltype(x), (lstm.out_dims, raw_size(x, 2), 1), ONNXExport.output_name("LSTM")
        )
        y_c = value_info(
            eltype(x), (lstm.out_dims, raw_size(x, 2), 1), ONNXExport.output_name("LSTM")
        )
        onnx_op(
            "LSTM",
            (x, w, r, b, sequence_lens, initial_h, initial_c),
            (y, y_h, y_c);
            attr=attr,
        )

        # Drop num_directions dimension.
        y_h = dropdims(y_h; dims=3)
        y_c = dropdims(y_c; dims=3)

        return (y_h, (y_h, y_c)), st
    end
end

function (gru::GRUCell)(x::ProbeMatrix, ps, st::NamedTuple)
    return _gru(gru, x, nothing, ps, st)
end

const _GRUCellInputType = Tuple{<:ProbeMatrix,Tuple{<:AbstractMatrix}}

function (gru::GRUCell)((x, (hidden_state,))::_GRUCellInputType, ps, st::NamedTuple)
    return _gru(gru, x, hidden_state, ps, st)
end

"Reorder the rows of W from the Lux rzh to the ONNX zrh order."
function gru_reorder(W)
    n = size(W, 1) ÷ 3
    Wr = selectdim(W, 1, (1:n))
    Wz = selectdim(W, 1, (1:n) .+ n)
    Wh = selectdim(W, 1, (1:n) .+ 2 * n)

    return vcat(Wz, Wr, Wh)
end

function _gru(gru, x, hidden_state, ps, st; return_sequence=false)
    @assert ndims(x) == 2 || ndims(x) == 3

    # Add sequence dimension and initialize carry.
    if ndims(x) == 2
        x = unsqueeze(x, 3)
    end
    if isnothing(hidden_state)
        hidden_state, st = init_hidden_state(gru, x, ps, st)
    end
    if !isnothing(hidden_state)
        hidden_state = unsqueeze(hidden_state, 3)
    end

    attr = (hidden_size=gru.out_dims, linear_before_reset=1)

    w = probe(unsqueeze(gru_reorder(ps.weight_ih)', 3), "W")
    r = probe(unsqueeze(gru_reorder(ps.weight_hh)', 3), "R")
    if Lux.has_bias(gru)
        bias_ih = gru_reorder(ps.bias_ih)
        bias_hh = gru_reorder(ps.bias_hh)
        b = probe(unsqueeze(vcat(bias_ih, bias_hh), 2), "B")
    else
        b = probe(nothing)
    end
    sequence_lens = probe(nothing)
    initial_h = probe(hidden_state, "initial_h")

    if return_sequence
        y = value_info(
            eltype(x),
            (gru.out_dims, raw_size(x, 2), 1, raw_size(x, 3)),
            ONNXExport.output_name("GRU"),
        )
        onnx_op("GRU", (x, w, r, b, sequence_lens, initial_h), (y,); attr=attr)

        # Drop num_directions dimension.
        y = dropdims(y; dims=3)

        return (ProbeVectorOfArrays(y), nothing), st
    else
        y = probe(nothing)
        y_h = value_info(
            eltype(x), (gru.out_dims, raw_size(x, 2), 1), ONNXExport.output_name("GRU")
        )
        onnx_op("GRU", (x, w, r, b, sequence_lens, initial_h), (y, y_h); attr=attr)

        # Drop num_directions dimension.
        y_h = dropdims(y_h; dims=3)

        return (y_h, (y_h,)), st
    end
end

function (r::Recurrence{False})(
    x::Tuple{ProbeMatrix,Vararg{ProbeMatrix}}, ps, st::NamedTuple
)
    xp = cat(x...; dims=3)
    return Lux.apply(r, ProbeVectorOfArrays(xp), ps, st)
end
function (r::Recurrence{True})(
    x::Tuple{ProbeMatrix,Vararg{ProbeMatrix}}, ps, st::NamedTuple
)
    xp = cat(x...; dims=3)
    return Lux.apply(r, ProbeVectorOfArrays(xp), ps, st)
end

function (r::Recurrence)(x::ProbeArray, ps, st::NamedTuple)
    if r.ordering isa TimeLastIndex
        # No permutation needed.
    elseif r.ordering isa BatchLastIndex
        # ProbeVectorOfArrays slices along the last dimension. We must permute such that the
        # time/sequence dimension is last.
        perm = (1:(ndims(x) - 2)..., ndims(x), ndims(x) - 1)
        x = permutedims(x, perm)
    else
        error("$(typeof(r.ordering)) is an unknown and unsupported ordering.")
    end

    return Lux.apply(r, ProbeVectorOfArrays(x), ps, st)
end

function (r::Recurrence{False})(x::ProbeVectorOfArrays, ps, st::NamedTuple)
    return _recurrence(r, x, ps, st)
end
function (r::Recurrence{True})(x::ProbeVectorOfArrays, ps, st::NamedTuple)
    return _recurrence(r, x, ps, st)
end

function _recurrence(r::Recurrence, x::ProbeVectorOfArrays, ps, st)
    return_sequence = dynamic(r.return_sequence)

    if r.cell isa RNNCell
        (y, carry), st = _rnn(
            r.cell, parent(x), nothing, ps, st; return_sequence=return_sequence
        )
        return y, st
    elseif r.cell isa LSTMCell
        (y, carry), st = _lstm(
            r.cell, parent(x), nothing, nothing, ps, st; return_sequence=return_sequence
        )
        return y, st
    elseif r.cell isa GRUCell
        (y, carry), st = _gru(
            r.cell, parent(x), nothing, ps, st; return_sequence=return_sequence
        )
        return y, st
    else
        # Note: Support for other cell types could be added but would require the Scan
        #       operator to iterate over the sequence slices.
        error(
            "ONNX export of Recurrence only supports cells of type RNNCell, LSTMCell, or " *
            "GRUcell. Feel free to file an issue.",
        )
    end
end

# TODO: Performance of BidirectionalRNN could be improved (presumably by a lot), as the RNN,
#       LSTM, and GRU ONNX operators support backwards and bidirectional modes.
