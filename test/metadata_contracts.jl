@testitem "Metadata product chains describe the complete call" begin
    include("shape_checks.jl")

    for flip in (adjoint, transpose), n in (0, 1, 3)
        a, b = flip(fill(true, n)), fill(true, n)
        dot_result, _ = check_call(*, a, b; status=:unknown)
        @test value_rank(dot_result.value) == 0
        for tail in (([1.0, 2.0, 3.0],), (ones(2, 3),), (2.0,),
                     (ones(2, 3), ones(3)))
            check_call(*, a, b, tail...; status=:unknown)
        end
    end

    # A * r * x scales A even when the binary A * r would fail.
    for flip in (adjoint, transpose)
        k, n = SymbolicAxis(:k), SymbolicAxis(:n)
        A, x = matrix_info(Float32, 2, k), vector_info(Float64, n)
        r = infer_call(flip, ValueInfo[x]).value
        product = infer_call(*, ValueInfo[A, r, x])
        @test product.status === :supported
        @test value_axes(product.value) == value_axes(A)
        @test element_type(product.value) === Float64

        for width in (0, 1, 2), len in (0, 1, 3)
            a, b = ones(Float32, 2, width), ones(2, 2)
            v, u = ones(len), ones(2)
            row = flip(v)
            for xs in ((a, row, v), (a, row, v, 0.5), (0.5, a, row, v),
                       (b, a, row, v), (a, row, ones(len, 2), u))
                result, actual = check_call(*, xs...)
                @test value_axes(result.value) == axes(a)
                shifted = infer_call(broadcast, ValueInfo[known_info(+), result.value, value_info(u)])
                @test value_axes(shifted.value) == axes(actual .+ u)
            end
            prefix = infer_call(*, ValueInfo[value_info(a), value_info(row)])
            if width == 1
                grouped = infer_call(*, ValueInfo[prefix.value, value_info(v)])
                @test value_axes(grouped.value) == axes((a * row) * v) == axes(u)
                for xs in ((a, row, row, v), (a, row, v, 0.5, 0.5))
                    check_call(*, xs...)
                end
            else
                @test prefix.status === :incompatible
            end
            boolrow, bits = flip(fill(true, len)), fill(true, len)
            check_call(*, a, boolrow, bits; status=:unknown)
        end
        for T in (Bool, Float64)
            row = flip(ones(T, 2))
            xs = (ones(2, 1), row, ones(T, 3))
            @test_throws DimensionMismatch (*(xs...))
            @test infer_call(*, ValueInfo[value_info(z) for z in xs]).status === :incompatible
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
    test_facts(() -> "custom ternary *", custom_result.value, *(a, b, c); exact=false)
    @test calls[] == 1

    # Positive controls retain supported chain facts and real incompatibility.
    for xs in ((ones(2, 3), ones(3, 4), ones(4)),
               (2.0, ones(2, 3), ones(3)), (ones(2, 3), ones(3), 2.0))
        check_call(*, xs...)
    end
    @test infer_call(*, ValueInfo[value_info(a), value_info(b), scalar_info(Float64)]).status === :incompatible
    @test_throws DimensionMismatch (a * b * 2.0)
end

@testitem "Row indexing preserves partial element bounds" begin
    include("shape_checks.jl")

    # hcat knows these rows' shapes but conservatively keeps an Any element
    # bound. Indexing must not turn it into the exact eltype Any.
    for flip in (adjoint, transpose), x in (BigFloat[1, 2], Real[1, 2.0])
        parts = (flip(x), 3.0)
        row, actual_row = check_call(hcat, parts...; status=:unknown, family=true)
        for indices in ((:, :), (:, [3, 1]), (:, Int[]))
            result = infer_call(getindex, ValueInfo[row.value; known_info.(indices)...])
            actual = getindex(actual_row, indices...)
            test_facts(() -> "partial row$indices", result.value, actual; exact=false, family=true)
            @test axes(actual) == value_axes(result.value)
        end
    end
end

@testitem "Metadata division never invokes custom promotion" begin
    include("shape_checks.jl")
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
        foreach(a -> check_call(/, a, one(S)), (fill(one(T), 3), fill(one(T), 2, 3)))
    end
end

@testitem "Row gathers retain only version-independent facts" begin
    include("shape_checks.jl")

    signed_types = (Int8, Int16, Int32, Int64, Int128)
    for flip in (adjoint, transpose), x in (Bool[1, 0, 1], Float64[1, 2, 3])
        row = flip(x)
        for I in signed_types, indices in (I[], I[3, 1], reshape(I[3, 1], 1, 2))
            known = I === Int && indices isa Vector
            result, actual = check_call(getindex, row, :, indices; status=known ? :supported : :unknown)
            if indices isa Vector
                @test value_axes(result.value) == axes(actual)
                if !known
                    @test result.value.family === :unknown
                    # The gathered result can be a matrix or a row vector;
                    # its product with a vector cannot claim one result rank.
                    product = infer_call(*, ValueInfo[result.value, vector_info(Float64, length(indices))])
                    @test product.status === :unknown
                    @test value_axes(product.value) === nothing
                end
            else
                @test value_axes(result.value) === nothing
            end
        end
        # Unsigned gathers use the ordinary indexing rule on all versions.
        for indices in (UInt8[3, 1], reshape(UInt8[3, 1], 1, 2))
            check_call(getindex, row, :, indices)
        end
    end
end

@testitem "Boolean scaling allows both materialized array types" begin
    include("shape_checks.jl")

    for dims in ((0,), (3,), (0, 2), (2, 3), (2, 1, 3))
        plain, packed = fill(true, dims), trues(dims)
        for a in (plain, packed, view(plain, axes(plain)...), view(packed, axes(packed)...)), s in (false, true)
            check_call(*, s, a)
            check_call(*, a, s)
        end
    end
    # Row families and non-Bool scaling retain their more precise facts.
    for flip in (adjoint, transpose), args in ((true, flip(Bool[1, 0])), (flip(Bool[1, 0]), true))
        check_call(*, args...)
    end
    result = infer_call(*, ValueInfo[scalar_info(Float64), vector_info(Bool, 3; container_type=Vector{Bool})])
    @test result.status === :supported && type_bound(result.value) === Vector{Float64}
    broadcast_result = infer_call(broadcast, ValueInfo[known_info(*), scalar_info(Bool),
                                                     vector_info(Bool, 3; container_type=Vector{Bool})])
    @test broadcast_result.status === :supported && type_bound(broadcast_result.value) === BitVector
end
