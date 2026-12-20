@testsnippet BufferChecks begin
    # Query and allocate before the first real call. A counter, when
    # supplied, detects a pilot call and proves the real method ran.
    function check_buffer(f, x, args...; calls=nothing)
        before = isnothing(calls) ? nothing : calls[]
        sig = output_signature(f, x, args...)
        dest = alloc_output(f, x, args...)
        isnothing(calls) || @test calls[] == before
        y = f(x, args...)
        isnothing(calls) || @test calls[] > before
        @test size(dest) == sig.size == size(y)
        @test eltype(y) <: sig.eltype === eltype(dest)
        if y isa Number
            dest[] = y
            @test dest[] === y
        else
            @test copyto!(dest, y) == y
        end
        y
    end
end
