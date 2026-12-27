include("shape_checks.jl")

# Containers of one shape: arrays, views and, for Bool, packed storage.
containers(T) = T === Bool ? (:array, :view, :bit, :bitview) : (:array, :view)
arrays(T, dims...) = [arr(T, dims...; container) for container in containers(T)]
rows(T, d) = [flip(f, x) for f in (adjoint, transpose) for x in arrays(T, d)]
wrapped(T, m, n) = [flip(adjoint, x) for x in arrays(T, m, n)]
unknown(f, args...; kwargs...) = @test infer(call(f, args...; kwargs...)).status === :unknown

@testset "products, counts and quantifiers reduce like sum" begin
    for T in SHAPE_TYPES, f in (prod, count, any, all, median)
        if f in (count, any, all) && T !== Bool
            unknown(f, arr(T, 2)); unknown(f, scalar(T))
            continue
        end
        for x in (arrays(T, :n)..., arrays(T, :m, :n)..., arr(T, Unknown(:u), :n), rows(T, :n)..., wrapped(T, :m, :n)...)
            check_case(call(f, x))
            for dims in (1, 2, (1, 2), (2,))
                # median slices the array, so its dims must exist.
                f === median && x isa Leaf && length(x.dims) == 1 && dims != 1 ?
                    unknown(f, x; dims=Known(dims)) : check_case(call(f, x; dims=Known(dims)))
            end
        end
        unknown(f, arr(T, 2, 2); dims=Known(0)); unknown(f, arr(T, 2, 2); dims=scalar(Int)); unknown(f, arr(T, 2), arr(T, 2))
        # Over no dimension the others copy; median has no such method, and
        # Julia returns eltype Union{} for an empty array.
        f === median ? unknown(f, arr(T, 0); dims=Known(())) : check_case(call(f, arr(T, :m, :n); dims=Known(())))
        f === median ? unknown(f, scalar(T)) : check_case(call(f, scalar(T)))
    end
end

@testset "copy, reverse, sort and identity keep the axes" begin
    for T in SHAPE_TYPES
        for x in (arrays(T, :n)..., arrays(T, :m, :n)..., arrays(T, 2, :n, Unknown(:u))..., rows(T, :n)..., wrapped(T, :m, :n)...)
            foreach(f -> check_case(call(f, x)), (identity, copy, reverse))
        end
        for x in arrays(T, :n)
            check_case(call(sort, x))
            check_case(call(reverse, x; dims=Known(1)))
            unknown(sort, x; dims=Known(1)); unknown(reverse, x; dims=Known(2))
        end
        for x in (arrays(T, :m, :n)..., rows(T, :n)..., wrapped(T, :m, :n)...)
            for d in (1, 2), f in (sort, reverse)
                check_case(call(f, x; dims=Known(d)))
            end
            unknown(sort, x); unknown(sort, x; dims=Known(3)); unknown(sort, x; rev=Known(true))
        end
        check_case(call(identity, scalar(T))); check_case(call(copy, scalar(T)))
        unknown(reverse, scalar(T)); unknown(copy, arr(T, 2), arr(T, 2)); unknown(identity, arr(T, 2), arr(T, 2))
    end
    @test known_value(infer(call(identity, Known(3))).value).value === 3
    # A range is reversed and sorted into a range, not an Array.
    foreach(f -> (@test infer_call(f, ValueInfo[value_info(1:3)]).status === :unknown), (copy, reverse, sort, vec))
end

@testset "diff shortens one known dimension" begin
    for T in SHAPE_TYPES
        for x in arrays(T, :n)
            check_case(call(diff, x)); check_case(call(diff, x; dims=Known(1))); unknown(diff, x; dims=Known(2))
        end
        for n in 0:3
            @test value_axes(check_case(call(diff, arr(T, n))).value) === (Base.OneTo(max(n - 1, 0)),)
        end
        for x in (arrays(T, :m, :n)..., arrays(T, 2, :n)..., rows(T, :n)..., wrapped(T, :m, :n)...), d in (1, 2)
            check_case(call(diff, x; dims=Known(d)))
        end
        unknown(diff, arr(T, 2, 2)); unknown(diff, scalar(T))
    end
end

@testset "vec and permutedims" begin
    for T in SHAPE_TYPES
        for x in (arrays(T, :n)..., rows(T, :n)...)
            check_case(call(vec, x))
        end
        for x in (arr(T, :m, :n), arr(T, 2, 3), arr(T, 1, :n), arr(T, :n, 1), arr(T, 2, :n), (T === Bool ? (arr(T, :m, :n; container=:bit),) : ())...)
            check_case(call(vec, x))
        end
        for x in (arr(T, :m, :n; container=:view), wrapped(T, :m, :n)...)
            check_case(call(vec, x); status=:unknown)
        end
        # vec(x) and x[:] list the same elements, so they have the same axis.
        for (x, axis) in ((arr(T, 1, :n), SymbolicAxis(:n)), (arr(T, 2, 3), Base.OneTo(6)), (arr(T, 2, :n), nothing),
                          (arr(T, 0, :n), Base.OneTo(0)), (arr(T, Unknown(:u), :n, 0), Base.OneTo(0)))
            @test value_axes(check_case(call(vec, x)).value) === value_axes(check_case(call(getindex, x, Known(:))).value) === (axis,)
        end
        for x in arrays(T, :n)
            check_case(call(permutedims, x); status=x.container in (:array, :bit) ? :supported : :unknown)
        end
        for x in (arrays(T, :m, :n)..., rows(T, :n)..., wrapped(T, :m, :n)...)
            check_case(call(permutedims, x)); check_case(call(permutedims, x, Known((2, 1)))); check_case(call(permutedims, x, Known((1, 2))))
        end
        for x in arrays(T, :m, 2, :n), perm in ((2, 3, 1), [3, 1, 2])
            check_case(call(permutedims, x, Known(perm)))
        end
        unknown(permutedims, arr(T, 2, 2, 2)); unknown(permutedims, arr(T, 2, 2), Known((1, 1)))
        unknown(permutedims, arr(T, 2, 2), Known((1,))); unknown(permutedims, arr(T, 2, 2), arr(Int, 2)); unknown(permutedims)
    end
end

@testset "dot, norm and diag" begin
    for T in SHAPE_TYPES, U in SHAPE_TYPES, x in arrays(T, :n), y in arrays(U, :n)
        check_case(call(dot, x, y); status=T === U === Bool ? :unknown : :supported)
    end
    for T in SHAPE_TYPES
        T === Bool || check_case(call(dot, arr(T, :m), arr(T, :n)))
        check_case(call(dot, arr(T, 2), arr(T, 3)); status=:incompatible)
        unknown(dot, arr(T, 2, 2), arr(T, 2, 2)); unknown(dot, arr(T, 2)); unknown(dot, only(rows(T, 2)[1:1]), arr(T, 2))
        for x in (arrays(T, :n)..., arrays(T, :m, :n)..., rows(T, :n)..., wrapped(T, :m, :n)..., scalar(T))
            check_case(call(norm, x))
        end
        unknown(norm, arr(T, 2), Known(1)); unknown(norm, arr(T, 2); dims=Known(1))
        for x in (arrays(T, :m, :n)..., arrays(T, :n, :n)..., arrays(T, 2, 3)..., arrays(T, 0, :n)..., arrays(T, 1, :n)..., rows(T, :n)..., wrapped(T, :m, :n)...)
            check_case(call(diag, x))
        end
        @test value_axes(infer(call(diag, arr(T, :n, :n))).value) === (SymbolicAxis(:n),)
        @test value_axes(infer(call(diag, arr(T, 1, :n))).value) === (nothing,)
        @test value_axes(infer(call(diag, arr(T, 0, :n))).value) === (Base.OneTo(0),)
        unknown(diag, arr(T, 2)); unknown(diag, arr(T, 2, 2), Known(1))
    end
end

@testset "quantile has one value per probability" begin
    for T in SHAPE_TYPES, P in SHAPE_TYPES, x in arrays(T, :n)
        check_case(call(quantile, x, scalar(P)))
        foreach(p -> check_case(call(quantile, x, p)), arrays(P, :k))
    end
    unknown(quantile, arr(Float64, 2, 2), scalar(Float64)); unknown(quantile, arr(Float64, 2), arr(Float64, 2, 2))
    unknown(quantile, arr(Float64, 2)); unknown(quantile, arr(Float64, 2), scalar(Float64); alpha=Known(0.5))
end

@testset "element types match Julia for every machine type" begin
    exact(f, args...) = check_call(f, args...; exact_type=true)
    for T in MACHINE_TYPES
        v, M = fill(one(T), 3), fill(one(T), 2, 2)
        foreach(f -> exact(f, v), (copy, reverse, sort, diff, vec, prod, median, norm))
        foreach(f -> exact(f, M), (copy, reverse, vec, permutedims, prod, median, norm, diag))
        foreach(f -> exact(f, one(T)), (identity, copy, prod, norm))
        for U in MACHINE_TYPES
            T === U === Bool || exact(dot, v, fill(one(U), 3))
            exact(quantile, v, one(U)); exact(quantile, v, [one(U)])
        end
    end
end

@testset "custom numbers and arrays keep their own methods" begin
    big, vectors = scalar_info(BigFloat), ValueInfo[vector_info(BigFloat, 2), ValueInfo(type_bound=AbstractVector{Float64}, element_type=Float64, axes=(Base.OneTo(2),))]
    for f in (identity, copy, reverse, sort, diff, vec, permutedims, prod, count, any, all, median, norm, diag), x in (big, vectors...)
        @test infer_call(f, ValueInfo[x]).status === :unknown
    end
    for x in vectors
        @test infer_call(dot, ValueInfo[x, vector_info(Float64, 3)]).status === :unknown
        @test infer_call(quantile, ValueInfo[x, scalar_info(Float64)]).status === :unknown
    end
end
