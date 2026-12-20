@testsnippet QuantileProbe begin
    struct ProbeVector{T} <: AbstractVector{T}
        data::Vector{T}
    end
    const reads = Ref(0)
    Base.size(v::ProbeVector) = size(v.data)
    Base.getindex(v::ProbeVector, i::Int) = (reads[] += 1; v.data[i])
end

@testitem "Quantile allocation accounts for probability types" setup=[QuantileProbe] begin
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
    p = ProbeVector([0.25, 0.75])
    @test output_signature(quantile, Float32[0, 1], p) == (; size=(2,), eltype=Float64)
    @test reads[] == 0
    @test p[1] == 0.25
    @test reads[] == 1
end

@testitem "Quantile inference uses the supplied containers" setup=[BufferChecks, QuantileProbe] begin
    using Statistics

    struct Probability <: Real
        p::Float64
    end
    const calls = Ref(0)
    function Statistics.quantile(v::AbstractVector{Float64}, q::Probability)
        calls[] += 1
        quantile(v, q.p)
    end
    function Statistics.quantile(v::Vector{Float64}, q::Probability)
        calls[] += 1
        Float32(quantile(v, q.p))
    end
    Statistics.quantile(v::AbstractVector{Float64}, qs::Vector{Probability}) =
        map(q -> quantile(v, q), qs)

    @test output_signature(quantile, ProbeVector([0.0, 1.0]), Probability(0.1)).size == ()
    @test calls[] == 0
    @test reads[] == 0

    struct ArrayQuery <: Real end
    Statistics.quantile(::Vector{Float64}, ::ArrayQuery) = [1.0]
    @test_throws ArgumentError alloc_output(quantile, [0.0, 1.0], ArrayQuery())

    x = [0.0, 1.0]
    q = Probability(0.1)
    for p in (q, [q, Probability(0.8)])
        before = calls[]
        @test_throws ArgumentError output_eltype(quantile, Float64, p)
        @test calls[] == before
        for v in (x, view(x, :))
            y = check_buffer(quantile, v, p; calls)
            @test eltype(y) === (v === x ? Float32 : Float64)
        end
    end

    # A custom container can also select a wider method with ordinary
    # Float32 data and probabilities. Division by three exposes narrowing.
    function Statistics.quantile(v::ProbeVector{Float32}, p::Union{Float32,Vector{Float32}})
        calls[] += 1
        quantile(Float64.(v), p) ./ 3
    end
    function Statistics.quantile(v::Vector{Float32}, p::ProbeVector{Float32})
        calls[] += 1
        quantile(v, Float64.(p)) ./ 3
    end
    data, probs = Float32[0, 1], Float32[0.125, 0.875]
    for (v, p) in ((ProbeVector(data), first(probs)), (ProbeVector(data), probs),
                   (data, ProbeVector(probs)))
        before = reads[]
        @test output_signature(quantile, v, p).eltype === Float64
        @test reads[] == before
        y = check_buffer(quantile, v, p; calls)
        @test reads[] > before
        @test y != Float32.(y)
    end
end
