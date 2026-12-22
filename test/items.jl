@testitem "Metadata-only scalar and vector signatures" begin
    include("metadata.jl")
end

@testitem "Metadata symbolic axes and array rules" begin
    include("metadata_shapes.jl")
end

@testitem "Metadata rules for copies, rearrangements and vector functions" begin
    include("metadata_array_functions.jl")
end
