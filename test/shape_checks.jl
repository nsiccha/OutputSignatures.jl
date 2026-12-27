using Test, OutputSignatures, LinearAlgebra, Statistics, LogExpFunctions

# Property checks for symbolic/unknown axes. A case is an expression over
# leaves whose axes are known lengths, symbolic names, or unknown lengths. For
# every assignment of lengths 0:3 to those names, the actual Julia call is the
# oracle: a supported result's facts must hold whenever the call succeeds, and
# an incompatible result must fail for every assignment.

struct Unknown
    name::Symbol
end
struct Leaf
    T::Type
    dims::Tuple
    container::Symbol
end
struct Known
    value::Any
end
struct Call
    f::Any
    args::Vector{Any}
    kwargs::Vector{Pair{Symbol,Any}}
end
call(f, args...; kwargs...) = Call(f, Any[args...], Pair{Symbol,Any}[k => v for (k, v) in kwargs])

scalar(T) = Leaf(T, (), :scalar)
arr(T, dims...; container=:array) = Leaf(T, dims, container)
flip(f, x) = call(f, x)

_descr_axis(d::Int) = d
_descr_axis(d::Symbol) = SymbolicAxis(d)
_descr_axis(::Unknown) = nothing
_length(d::Int, b) = d
_length(d::Symbol, b) = b[d]
_length(d::Unknown, b) = b[d.name]
names_of(d::Int) = Symbol[]
names_of(d::Symbol) = [d]
names_of(d::Unknown) = [d.name]
names_of(x::Leaf) = reduce(vcat, map(names_of, x.dims); init=Symbol[])
names_of(::Known) = Symbol[]
names_of(c::Call) = reduce(vcat, map(names_of, c.args); init=Symbol[])

function meta(x::Leaf)
    x.container === :scalar && return scalar_info(x.T)
    N = length(x.dims)
    container_type = x.container === :bit ? BitArray{N} :
                     x.container in (:view, :bitview) ? AbstractArray{x.T,N} : Array{x.T,N}
    array_info(x.T, map(_descr_axis, x.dims)...; container_type)
end
meta(x::Known) = known_info(x.value)
meta(c::Call) = infer(c).value
infer(c::Call) = infer_call(c.f, ValueInfo[meta(a) for a in c.args];
                            kwargs=Pair{Symbol,ValueInfo}[k => meta(v) for (k, v) in c.kwargs])

function actual(x::Leaf, b)
    x.container === :scalar && return one(x.T)
    lens = map(d -> _length(d, b), x.dims)
    x.container === :bit && return trues(lens...)
    x.container === :view && return view(fill(one(x.T), (lens .+ 1)...), map(n -> 1:n, lens)...)
    x.container === :bitview && return view(trues((lens .+ 1)...), map(n -> 1:n, lens)...)
    fill(one(x.T), lens...)
end
actual(x::Known, b) = x.value
actual(c::Call, b) = c.f(map(a -> actual(a, b), c.args)...;
                         (k => actual(v, b) for (k, v) in c.kwargs)...)

axis_holds(ax::AbstractUnitRange, n, b) = length(ax) == n
axis_holds(ax::SymbolicAxis, n, b) = b[ax.name] == n
axis_holds(::Nothing, n, b) = true

# A supported descriptor is exact: element type, axes, rank, Julia type bound
# and the container family that later rules rely on (row vector or array).
# Both kinds of case below, and any test that calls Julia itself, use this.
function facts_hold(info::ValueInfo, x, b; exact::Bool, family::Bool=exact)
    x isa type_bound(info) || return false
    E = x isa AbstractArray ? eltype(x) : typeof(x)
    (exact ? E == element_type(info) : E <: element_type(info)) || return false
    axs = value_axes(info)
    axs === nothing && return true
    value_rank(info) == ndims(x) || return false
    all(axis_holds(a, n, b) for (a, n) in zip(axs, size(x))) || return false
    n = value_length(info)
    n === nothing || n == length(x) || return false
    !family || value_info(x).family === info.family
end
function test_facts(what, info::ValueInfo, x, b=Dict{Symbol,Int}(); kwargs...)
    ok = facts_hold(info, x, b; kwargs...)
    ok || println("FACTS FAIL: ", what(), " => ", typeof(x), " ", axes(x), " claimed ", type_bound(info), " ", value_axes(info), " ", info.family, " ", b)
    @test ok
end

# A concrete argument as a query sees it: numbers and arrays by type and axes
# alone, anything else (a callable, `:`, a `Val`) as a constant.
describe(x::Union{Number,AbstractArray}) = value_info(x)
describe(x) = known_info(x)

# Compare the query for one concrete call with the value Julia returns, and
# return both. `exact_type` also requires the bound to be the value's own type.
function check_call(@nospecialize(f), @nospecialize(xs...); status::Symbol=:supported,
                    family::Bool=status === :supported, exact_type::Bool=false, kwargs...)
    result = infer_call(f, ValueInfo[describe(x) for x in xs];
                        kwargs=Pair{Symbol,ValueInfo}[k => known_info(v) for (k, v) in kwargs])
    y = f(xs...; kwargs...)
    @test result.status === status
    test_facts(() -> "$f$(map(typeof, xs)) $(NamedTuple(kwargs))", result.value, y; exact=status === :supported, family)
    # Every length is known here, so a supported result must know its axes too.
    status === :supported && @test value_axes(result.value) == axes(y)
    exact_type && @test type_bound(result.value) === typeof(y)
    result, y
end

bindings(names) = isempty(names) ? [Dict{Symbol,Int}()] :
    vec([Dict(zip(names, ls)) for ls in Iterators.product(ntuple(_ -> 0:3, length(names))...)])

show_case(x::Leaf) = "$(x.container){$(x.T)}$(x.dims)"
show_case(x::Known) = repr(x.value)
show_case(c::Call) = "$(c.f)(" * join(map(show_case, c.args), ", ") * join(("; $k=$(show_case(v))" for (k, v) in c.kwargs)) * ")"

# Operands built by calls (row vectors, chains) must themselves be supported.
supported_operands(c::Call) = all(a -> !(a isa Call) || infer(a).status === :supported && supported_operands(a), c.args)

# `family=true` also checks the container family of a partial (unknown) result.
function check_case(c::Call; status=:supported, family::Bool=status === :supported)
    @test supported_operands(c)
    result = infer(c)
    @test result.status === status
    status === :supported && @test isempty(result.reason)
    successes = 0
    for b in bindings(unique(names_of(c)))
        x = try
            actual(c, b)
        catch err
            # Facts only describe successful calls. Some lengths fail in Julia
            # itself (Julia 1.10 cannot reduce an empty adjoint along dims).
            err isa Union{DimensionMismatch,BoundsError,ArgumentError,MethodError} || rethrow()
            continue
        end
        successes += 1
        @test status !== :incompatible
        status === :incompatible && break
        test_facts(() -> show_case(c), result.value, x, b; exact=status === :supported, family)
    end
    # A rule that never meets a successful call would prove nothing.
    status === :incompatible ? @test(successes == 0) : @test(successes > 0)
    result
end

# Shape rules do not depend on the element type beyond Bool's special
# arithmetic; element types are checked exhaustively below.
const SHAPE_TYPES = (Bool, Int8, Float16, Float64)

const MACHINE_TYPES = (Bool, Int8, Int16, Int32, Int64, Int128, UInt8, UInt16,
                       UInt32, UInt64, UInt128, Float16, Float32, Float64)
