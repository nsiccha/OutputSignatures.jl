@testitem "Metadata product chains describe the complete call" begin
    using LinearAlgebra

    function check_facts(result, actual)
        @test result.status !== :incompatible
        @test actual isa type_bound(result.value)
        @test eltype(actual) <: element_type(result.value)
        axs = value_axes(result.value)
        @test axs === nothing || axs == axes(actual)
    end

    for flip in (adjoint, transpose), n in (0, 1, 3)
        a, b = flip(fill(true, n)), fill(true, n)
        dot_result = infer_call(*, ValueInfo[value_info(a), value_info(b)])
        @test dot_result.status === :unknown
        @test value_rank(dot_result.value) == 0
        check_facts(dot_result, a * b)
        for tail in (([1.0, 2.0, 3.0],), (ones(2, 3),), (2.0,),
                     (ones(2, 3), ones(3)))
            xs = (a, b, tail...)
            result = infer_call(*, ValueInfo[value_info(x) for x in xs])
            @test result.status === :unknown
            check_facts(result, *(xs...))
        end
    end

    # All operands must satisfy the Base-method boundary before using a
    # prefix's facts: this valid custom ternary method ignores the prefix.
    struct ChainOperand <: Number end
    const calls = Ref(0)
    Base.:*(a::Matrix{Float64}, b::Vector{Float64}, ::ChainOperand) =
        (calls[] += 1; [42.0])
    a, b, c = ones(2, 3), ones(4), ChainOperand()
    custom_result = infer_call(*, ValueInfo[value_info(a), value_info(b), value_info(c)])
    @test custom_result.status === :unknown
    @test calls[] == 0
    check_facts(custom_result, *(a, b, c))
    @test calls[] == 1

    # Positive controls retain supported chain facts and real incompatibility.
    for xs in ((ones(2, 3), ones(3, 4), ones(4)),
               (2.0, ones(2, 3), ones(3)), (ones(2, 3), ones(3), 2.0))
        result = infer_call(*, ValueInfo[value_info(x) for x in xs])
        @test result.status === :supported
        check_facts(result, *(xs...))
    end
    @test infer_call(*, ValueInfo[value_info(a), value_info(b), scalar_info(Float64)]).status === :incompatible
    @test_throws DimensionMismatch (a * b * 2.0)
end

@testitem "Row indexing preserves partial element bounds" begin
    using LinearAlgebra

    # hcat knows these rows' shapes but conservatively keeps an Any element
    # bound. Indexing must not turn it into the exact eltype Any.
    for flip in (adjoint, transpose), x in (BigFloat[1, 2], Real[1, 2.0])
        parts = (flip(x), 3.0)
        row = infer_call(hcat, ValueInfo[value_info(p) for p in parts])
        @test row.status === :unknown
        actual_row = hcat(parts...)
        for indices in ((:, :), (:, [3, 1]), (:, Int[]))
            result = infer_call(getindex, ValueInfo[row.value; known_info.(indices)...])
            actual = getindex(actual_row, indices...)
            @test actual isa type_bound(result.value)
            @test eltype(actual) <: element_type(result.value)
            @test axes(actual) == value_axes(result.value)
            @test value_info(actual).family === result.value.family
        end
    end
end

@testitem "Metadata division never invokes custom promotion" begin
    struct PromotionOperand <: Number end
    const promotions = Ref(0)
    Base.promote_rule(::Type{PromotionOperand}, ::Type{Float64}) =
        (promotions[] += 1; Float64)

    for (a, b) in ((vector_info(PromotionOperand, 2), scalar_info(Float64)),
                   (matrix_info(Float64, 2, 2), scalar_info(PromotionOperand)))
        result = infer_call(/, ValueInfo[a, b])
        @test result.status === :unknown
        @test promotions[] == 0
    end
    # Prove the sentinel is live; absence of an effect above is meaningful.
    @test promote_type(PromotionOperand, Float64) === Float64
    @test promotions[] > 0

    for T in (Bool, Int8, Float32, Float64), S in (Bool, Int8, Float32, Float64)
        for a in (fill(one(T), 3), fill(one(T), 2, 3))
            b = one(S)
            result = infer_call(/, ValueInfo[value_info(a), value_info(b)])
            actual = a / b
            @test result.status === :supported
            @test actual isa type_bound(result.value)
            @test eltype(actual) === element_type(result.value)
            @test axes(actual) == value_axes(result.value)
        end
    end
end
