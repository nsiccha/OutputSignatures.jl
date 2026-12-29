include("shape_checks.jl")

struct MetadataCustomVector <: AbstractVector{Float64}
    n::Int
end
Base.size(x::MetadataCustomVector) = (x.n,)
Base.getindex(::MetadataCustomVector, ::Int) = error("metadata read a cell")

struct MetadataCustomNumber <: Number end
const metadata_custom_calls = Ref(0)
Base.:+(::MetadataCustomNumber, ::MetadataCustomNumber) =
    (metadata_custom_calls[] += 1; [1.0, 2.0])

@testset "metadata descriptors and unknown facts" begin
    @test value_rank(ValueInfo()) === nothing
    @test value_length(ValueInfo()) === nothing
    @test type_bound(ValueInfo()) === Any
    @test value_rank(scalar_info(Float64)) == 0
    @test value_rank(vector_info(Float64)) == 1
    @test value_length(vector_info(Float64)) === nothing
    @test value_length(vector_info(Float64, 0)) == 0
    @test value_length(vector_info(Float64, 1)) == 1
    @test value_axes(vector_info(Float64)) == (nothing,)
    @test value_axes(vector_info(Float64, 3)) == (Base.OneTo(3),)
    @test known_value(value_info(3)) isa UnknownValue
    @test known_value(value_info([1, 2])) isa UnknownValue
    @test known_value(known_info(nothing)) isa KnownValue
    @test known_value(known_info(nothing)).value === nothing
    @test known_value(ValueInfo()) isa UnknownValue
    @test typeof(vector_info(Float64, 2)) === typeof(vector_info(Float64, 2000)) === ValueInfo
    @test isempty(ValueInfo.parameters) && isempty(CallInfo.parameters) && isempty(KnownValue.parameters)
    @test value_rank(value_info(fill(1.0))) == 0
    @test type_bound(value_info(fill(1.0))) == Array{Float64,0}
    @test type_bound(value_info(fill(1.0))) != type_bound(scalar_info(Float64))
    @test value_rank(ValueInfo(type_bound=AbstractArray)) === nothing
    @test value_rank(ValueInfo(type_bound=AbstractMatrix, axes=(nothing, Base.OneTo(2)))) == 2
    abstract_view = vector_info(Float64, 3; container_type=AbstractVector{Float64})
    @test type_bound(abstract_view) === AbstractVector{Float64}
    @test value_axes(abstract_view) == (Base.OneTo(3),)
end

@testset "standard arrays with an element type bound" begin
    @test type_bound(vector_info(Any, 4)) === Vector{Any}
    @test type_bound(matrix_info(Real, 2, 3)) === Matrix{Real}
    axis = SymbolicAxis(:(axes(t, 1)))
    for dim in (0, 1, 4, axis, nothing)
        v = vector_info(Any, dim; container_type=AbstractVector)
        totals = infer_call(broadcast, ValueInfo[known_info(sum), v])
        scaled = infer_call(broadcast, ValueInfo[known_info(*), known_info(1), v])
        slice = infer_call(getindex, ValueInfo[v, known_info(:)])
        @test totals.status === scaled.status === :unknown
        @test slice.status === :supported
        expected_axis = dim isa Int ? Base.OneTo(dim) : dim
        infos = (v, totals.value, scaled.value, slice.value)
        for info in infos
            @test type_bound(info) == AbstractVector
            @test element_type(info) === Any
            @test value_axes(info) == (expected_axis,)
        end
        n = dim isa Int ? dim : 4
        lengths = Dict(axis.name => n)
        for x in (ones(n), fill([1.0, 2.0], n))
            for (info, y) in zip(infos, (x, sum.(x), 1 .* x, x[:]))
                test_facts(() -> "outer axis of $(typeof(x))", info, y, lengths;
                           exact=false, family=true)
            end
        end
    end

    m = matrix_info(Real, 2, 3; container_type=AbstractMatrix{<:Real})
    @test type_bound(m) == AbstractMatrix{<:Real}
    @test element_type(m) === Real
    test_facts(() -> "real matrix", m, ones(Int, 2, 3); exact=false, family=true)
    a = array_info(Real, 2, 1, 3; container_type=Array{Float64,3})
    @test type_bound(a) === Array{Float64,3}
    @test element_type(a) === Real
    test_facts(() -> "rank three", a, ones(2, 1, 3); exact=false, family=true)

    # The container must guarantee the rank and element bound. A concrete
    # element type is exact, even for an empty vector with bottom eltype.
    @test_throws ArgumentError vector_info(Any, 4; container_type=AbstractMatrix)
    @test_throws ArgumentError vector_info(Real, 4; container_type=AbstractVector)
    @test_throws ArgumentError vector_info(Real, 4; container_type=Vector{String})
    @test_throws ArgumentError vector_info(Float64, 0; container_type=Vector{Union{}})
end

@testset "scalar rules agree with Base type semantics" begin
    for T in MACHINE_TYPES
        for f in (+, -, *, exp, sum)
            check_call(f, one(T))
        end
        for S in MACHINE_TYPES, f in (+, -, *, /, ^)
            check_call(f, one(T), one(S))
        end
        for f in (+, *)
            check_call(f, one(T), true, Float32(2))
        end
    end
    @test type_bound(infer_call(+, ValueInfo[scalar_info(Bool), scalar_info(Bool)]).value) == Int
    @test type_bound(infer_call(^, ValueInfo[scalar_info(Int8), scalar_info(Int64)]).value) == Int8
end

@testset "scalar and vector integer indexing" begin
    for x in ([2., 4., 6.], Int8[2,4,6], [true,false,true], trues(3),
              view([2.,4.,6.], :), view([2.,4.,6.,8.,10.], 1:2:5))
        check_call(getindex, x, 2)
        for idx in (Int[], [1], [3,1,3], Int8[2,1], view([3,2,1], :))
            check_call(getindex, x, idx)
        end
    end
    source = vector_info(Float64; container_type=AbstractVector{Float64})
    @test value_rank(infer_call(getindex, ValueInfo[source, scalar_info(Int)]).value) == 0
    gather = infer_call(getindex, ValueInfo[source, vector_info(Int)])
    @test gather.status == :supported
    @test value_rank(gather.value) == 1 && value_length(gather.value) === nothing
    @test element_type(gather.value) == Float64
    mask = infer_call(getindex, ValueInfo[source, vector_info(Bool, 10)])
    @test mask.status == :unknown && value_length(mask.value) === nothing
    @test value_rank(mask.value) == 1
    opaque_elements = infer_call(getindex, ValueInfo[vector_info(Any), scalar_info(Int)])
    @test value_rank(opaque_elements.value) === nothing
    @test type_bound(opaque_elements.value) === Any
end

@testset "literal powers preserve Julia's special semantics" begin
    for T in MACHINE_TYPES, p in (-3, -2, -1, 0, 1, 2, 3, 4)
        check_call(Base.literal_pow, ^, one(T), Val(p); exact_type=true)
        check_call(broadcast, Base.literal_pow, ^, one(T), Val(p); exact_type=true)
        for n in (0, 1, 3), input in (fill(one(T), n), view(fill(one(T), n), :))
            check_call(broadcast, Base.literal_pow, ^, input, Val(p))
        end
    end
    literal = infer_call(broadcast, ValueInfo[known_info(Base.literal_pow), known_info(^),
                                             vector_info(Int8, 1), known_info(Val(-1))])
    @test type_bound(literal.value) == typeof(Int8[2] .^ -1) == Vector{Float64}
    @test (Int8[2] .^ -1) == [0.5]
    # Ordinary ^ intentionally retains its different Base semantics.
    ordinary = infer_call(broadcast, ValueInfo[known_info(^), vector_info(Int8, 1), known_info(-1)])
    @test type_bound(ordinary.value) == Vector{Int8}
    @test try broadcast(^, Int8[2], -1); false catch e; e isa DomainError end
    partial = infer_call(broadcast, ValueInfo[known_info(Base.literal_pow), known_info(^),
                                             vector_info(Int8), known_info(Val(-1))])
    @test partial.status == :supported
    @test value_rank(partial.value) == 1 && value_length(partial.value) === nothing
    for exponent in (value_info(Val(-1)), known_info(Val(:opaque)), ValueInfo())
        @test infer_call(Base.literal_pow, ValueInfo[known_info(^), scalar_info(Float64), exponent]).status == :unknown
        br = infer_call(broadcast, ValueInfo[known_info(Base.literal_pow), known_info(^), vector_info(Float64,3), exponent])
        @test br.status == :unknown
    end
    calls = Ref(0)
    other_power(x, p) = (calls[] += 1; x^p)
    @test infer_call(Base.literal_pow, ValueInfo[known_info(other_power), scalar_info(Int8), known_info(Val(-1))]).status == :unknown
    @test infer_call(broadcast, ValueInfo[known_info(Base.literal_pow), known_info(other_power), vector_info(Int8,3), known_info(Val(-1))]).status == :unknown
    @test calls[] == 0
end

@testset "broadcast singleton, empty, mixed types and views" begin
    for n in (0, 1, 3), T in (Bool, Int8, UInt8, Float16, Float32, Float64)
        x = fill(one(T), n)
        for f in (+, -, *, /, ^)
            for y in (one(T), [one(T)], copy(x), view(copy(x), :))
                check_call(broadcast, f, x, y)
            end
        end
        for f in (+, -, *, exp)
            check_call(broadcast, f, x)
        end
        check_call(broadcast, +, x, Float64(2))
        check_call(broadcast, *, view(x, :), Float32(2))
        check_call(sum, x)
        check_call(sum, view(x, :))
    end
    check_call(broadcast, +, true, true)
    check_call(broadcast, *, [true], [false])
    partial = vector_info(Float64)
    for n in (0, 1, 3)
        r = infer_call(broadcast, ValueInfo[known_info(+), partial, vector_info(Float64, n)])
        @test r.status == :supported
        @test value_length(r.value) === (n == 1 ? nothing : n)
        # All compatible concretizations obey the conditional output facts.
        for m in (0, 1, 3)
            (m == n || m == 1 || n == 1) || continue
            y = zeros(m) .+ zeros(n)
            @test value_length(r.value) === nothing || value_length(r.value) == length(y)
        end
    end
    r = infer_call(broadcast, ValueInfo[known_info(+), partial, partial])
    @test value_rank(r.value) == 1 && value_length(r.value) === nothing
    mismatch = infer_call(broadcast, ValueInfo[known_info(+), vector_info(Float64,0), vector_info(Float64,3)])
    @test mismatch.status == :incompatible
    @test try zeros(0) .+ zeros(3); false catch e; e isa DimensionMismatch end
    @test infer_call(broadcast, ValueInfo[known_info(+), ValueInfo(), scalar_info(Float64)]).status == :unknown
end

@testset "unavailable intermediate chain and vcat" begin
    for n in (0, 1, 5)
        alpha, beta, x, b, group = 0.5, 2.0, collect(1.0:n), [0.2,0.4], fill(2,n)
        # There are no numerical intermediates at query time.
        gather = infer_call(getindex, ValueInfo[vector_info(Float64,2), vector_info(Int,n)]).value
        scale = infer_call(broadcast, ValueInfo[known_info(*), scalar_info(Float64), vector_info(Float64,n)]).value
        shift = infer_call(broadcast, ValueInfo[known_info(+), scalar_info(Float64), scale, gather]).value
        total = infer_call(sum, ValueInfo[shift])
        actual = sum(alpha .+ beta .* x .+ b[group])
        @test total.status == :supported
        @test type_bound(total.value) == typeof(actual)
        @test value_axes(total.value) == axes(actual)
        @test value_length(shift) == n
        @test known_value(total.value) isa UnknownValue
        check_call(vcat, alpha, x, b)
        check_call(vcat, view(x,:), b)
        check_call(vcat, true, trues(n), Int8[1])
    end
    r = infer_call(vcat, ValueInfo[scalar_info(Float64), vector_info(Float64)])
    @test value_rank(r.value) == 1 && value_length(r.value) === nothing
end

@testset "unknown operations never run and never borrow allocation inference" begin
    calls = Ref(0)
    opaque(x) = (calls[] += 1; length(x))
    v = vector_info(Float64, 3)
    r = infer_call(opaque, ValueInfo[v])
    @test r.status == :unknown && value_rank(r.value) === nothing
    @test !isempty(r.reason)
    b = infer_call(broadcast, ValueInfo[known_info(opaque), v])
    @test b.status == :unknown && value_length(b.value) == 3
    @test type_bound(b.value) == AbstractVector
    # Partial element bounds must not become an exact Vector{Any} container.
    g = infer_call(getindex, ValueInfo[b.value, vector_info(Int,2)])
    @test [1.,2.] isa type_bound(g.value)
    @test trues(2) isa type_bound(g.value)
    @test calls[] == 0
    n = scalar_info(MetadataCustomNumber)
    @test infer_call(+, ValueInfo[n,n]).status == :unknown
    @test metadata_custom_calls[] == 0
    custom = value_info(MetadataCustomVector(2))
    @test value_length(custom) == 2
    @test infer_call(getindex, ValueInfo[custom, scalar_info(Int)]).status == :unknown
    @test infer_call(broadcast, ValueInfo[known_info(+), custom, v]).status == :unknown
    generic = ValueInfo(type_bound=AbstractVector, axes=value_axes(custom))
    for input in (generic, custom)
        result = infer_call(broadcast, ValueInfo[known_info(sum), input])
        @test result.status === :unknown
        @test value_axes(result.value) === nothing
    end
    @test infer_call(sum, ValueInfo[v]; kwargs=Pair{Symbol,ValueInfo}[:init=>known_info(0.0)]).status == :unknown
    @test infer_call(vcat, ValueInfo[v]; kwargs=Pair{Symbol,ValueInfo}[:dims=>known_info(1)]).status == :unknown
    @test infer_call(sum, ValueInfo[ValueInfo()]).status == :unknown
    @test infer_call(sum, ValueInfo[vector_info(Real, 3)]).status == :unknown
    @test infer_call(broadcast, ValueInfo[value_info(+), v, v]).status == :unknown
end
