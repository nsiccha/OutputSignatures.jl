@testitem "Quantile allocation accounts for probability types" begin
    using Statistics

    for T in (Bool, Int8, UInt8, Int, Float16, Float32, Float64),
        P in (Bool, Int8, UInt8, Int, Float16, Float32, Float64)
        x = T[0, 1]
        probabilities = P <: Integer ? P[0, 1] : P[0, 0.25, 1]
        for p in (probabilities..., probabilities, P[])
            actual = quantile(x, p)
            signature = output_signature(quantile, x, p)
            @test signature == (; size=size(actual), eltype=eltype(actual))
            buffer = alloc_output(quantile, x, p)
            @test size(buffer) == size(actual)
            @test eltype(buffer) === eltype(actual)
        end
    end

    # Outside primitive reals, the allocation API may infer a wider bound.
    # Include mixed probability types: map's container may widen from values.
    for x in (Float32[0, 1], Rational{Int}[0, 1], BigFloat[0, 1], Real[0, 1.0]),
        p in (1//4, big"0.25", [1//4, 3//4], Real[0.25f0, 0.75], Real[])
        actual = quantile(x, p)
        signature = output_signature(quantile, x, p)
        @test signature.size == size(actual)
        @test eltype(actual) <: signature.eltype
        buffer = alloc_output(quantile, x, p)
        @test size(buffer) == size(actual)
        @test eltype(actual) <: eltype(buffer)
    end

    # Signature queries must not scan probabilities, even when supplied as an
    # actual argument. This array's element access makes that observable.
    struct UnreadProbabilities <: AbstractVector{Float64} end
    const reads = Ref(0)
    Base.size(::UnreadProbabilities) = (2,)
    Base.getindex(::UnreadProbabilities, ::Int) = (reads[] += 1; 0.25)
    p = UnreadProbabilities()
    @test output_signature(quantile, Float32[0, 1], p) == (; size=(2,), eltype=Float64)
    @test reads[] == 0
    @test p[1] == 0.25
    @test reads[] == 1
end
