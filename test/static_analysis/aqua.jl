Aqua.test_all(
    ONNXExport;
    stale_deps=(; ignore=[:ScopedValues]),
    ambiguities=(;
        exclude=[
            Base.:*,
            Base.:+,
            Base.:-,
            Base.ceil,
            Base.floor,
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
    unbound_args=VERSION >= v"1.11",
)
