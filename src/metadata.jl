export ValueInfo, CallInfo, KnownValue, UnknownValue, SymbolicAxis
export value_info, known_info, scalar_info, vector_info, matrix_info, array_info, infer_call
export type_bound, element_type, value_axes, value_rank, value_length, known_value, axis_length

"""An explicitly unavailable constant (distinct from the known value `nothing`)."""
struct UnknownValue end

"""An explicitly supplied constant. Its value is ordinary data, not a type parameter."""
struct KnownValue
    value::Any
end

"""
    SymbolicAxis(name)

An axis whose length is not available yet but which has an identity, such as
an unbound declaration's `levels(g)` or `axes(M, 2)`. The name is ordinary data,
never a type parameter. Equal names denote the same axis, hence the same
length; different names may still have equal lengths. A symbolic axis can have
length 0 or 1, so broadcasting never assumes it is non-singleton.
"""
struct SymbolicAxis
    name::Any
end
Base.:(==)(a::SymbolicAxis, b::SymbolicAxis) = isequal(a.name, b.name)
Base.hash(a::SymbolicAxis, h::UInt) = hash(a.name, hash(SymbolicAxis, h))
Base.show(io::IO, a::SymbolicAxis) = print(io, "SymbolicAxis(", repr(a.name), ")")

"""
    axis_length(axis)

The length of a known axis, or `nothing` for a [`SymbolicAxis`](@ref) or an
unknown (`nothing`) axis.
"""
axis_length(ax::AbstractUnitRange) = length(ax)
axis_length(::Union{Nothing,SymbolicAxis}) = nothing

"""
    ValueInfo()
    ValueInfo(; type_bound=Any, element_type=Any, axes=nothing)

Cold numerical facts about a value, including one that does not exist yet.
`type_bound` and `element_type` are upper bounds. `axes=nothing` means unknown
rank; `()` means rank zero; `(nothing,)` means a vector of unknown length.
Each axis is an immutable integer unit range, a [`SymbolicAxis`](@ref), or
`nothing`. This general constructor makes no claim about a container's
indexing or broadcast methods. Prefer [`scalar_info`](@ref),
[`array_info`](@ref), or [`value_info`](@ref) when their stronger contracts
apply. All supplied facts must describe the same value.
"""
struct ValueInfo
    julia_type::Type
    element_type::Type
    axes::Union{Nothing,Tuple}
    constant::Union{UnknownValue,KnownValue}
    family::Symbol
end

_is_axis(a) = a === nothing || a isa AbstractUnitRange{Int} || a isa SymbolicAxis
function ValueInfo(; type_bound::Type=Any, element_type::Type=Any, axes=nothing)
    axes === nothing || all(_is_axis, axes) ||
        throw(ArgumentError("axes must contain integer unit ranges, SymbolicAxis entries, or nothing"))
    ValueInfo(type_bound, element_type, axes, UnknownValue(), :unknown)
end

"""Describe a numerical scalar of type `T` (or a subtype of `T`), without a value."""
function scalar_info(T::Type=Number)
    T <: Number || throw(ArgumentError("scalar_info requires a Number type bound"))
    ValueInfo(T, T, (), UnknownValue(), :scalar)
end

_axis(n::Integer) = n >= 0 ? Base.OneTo(Int(n)) :
    throw(ArgumentError("an axis length must be nonnegative"))
_axis(a::Union{Nothing,SymbolicAxis}) = a
_axis(@nospecialize(a)) =
    throw(ArgumentError("an axis is a nonnegative length, a SymbolicAxis, or nothing; got $(repr(a))"))

"""
    array_info(T, dims...; container_type=Array{T,length(dims)})

Describe an ordinary one-based Base array of rank `N = length(dims) ≥ 1`.
Each dimension is a nonnegative length, a
[`SymbolicAxis`](@ref), or `nothing` (unknown length).

The default `Array{T,N}` and `AbstractArray{T,N}` (which also permits views)
both specify the exact element type `T`. For nonconcrete `T`, use
`container_type=AbstractArray{<:T,N}` or a subtype to give an upper bound.
For concrete `T`, the container must be a subtype of `AbstractArray{T,N}`.

This constructor *asserts* standard Base indexing and broadcast semantics
independently of the type bound. It must not describe an arbitrary custom array.
`value_info(x)` checks this family for actual inputs.
"""
function array_info(T::Type, dims...; container_type::Type=Array{T,length(dims)})
    isempty(dims) && throw(ArgumentError("array_info requires rank ≥ 1; use scalar_info for scalars"))
    N = length(dims)
    bound = isconcretetype(T) ? AbstractArray{T,N} : AbstractArray{<:T,N}
    container_type <: bound ||
        throw(ArgumentError("container_type must be a subtype of $bound, got $container_type"))
    _array_result(T, map(_axis, dims); container_type)
end

"""
    vector_info(T, n=nothing; container_type=Vector{T})

[`array_info`](@ref) for a vector. `n` is a nonnegative length, a
[`SymbolicAxis`](@ref), or `nothing`. For example,
`container_type=AbstractVector{T}` describes an unavailable vector view.
Use `vector_info(Any, n; container_type=AbstractVector)` when the element
type is unknown. The default `vector_info(Any, n)` specifies `Vector{Any}`.
"""
vector_info(T::Type, n=nothing; container_type::Type=Vector{T}) =
    array_info(T, n; container_type)

"""
    matrix_info(T, m=nothing, n=nothing; container_type=Matrix{T})

[`array_info`](@ref) for a matrix with `m` rows and `n` columns.
For example, `matrix_info(Real, m, n; container_type=AbstractMatrix{<:Real})`
allows any real element type.
"""
matrix_info(T::Type, m=nothing, n=nothing; container_type::Type=Matrix{T}) =
    array_info(T, m, n; container_type)

type_bound(v::ValueInfo) = v.julia_type
element_type(v::ValueInfo) = v.element_type
value_axes(v::ValueInfo) = v.axes
value_rank(v::ValueInfo) = v.axes === nothing ? nothing : length(v.axes)
known_value(v::ValueInfo) = v.constant
# The declared constant itself, or `UnknownValue()`.
_constant(v::ValueInfo) = v.constant isa KnownValue ? v.constant.value : v.constant
function value_length(v::ValueInfo)
    v.axes === nothing && return nothing
    n = 1
    for ax in v.axes
        m = axis_length(ax)
        m === nothing && return nothing
        n = Base.checked_mul(n, m)
    end
    n
end

# This is a semantic boundary, not a guess from AbstractVector's type name.
# User-defined arrays/numbers may change broadcast/indexing/arithmetic methods.
const _MachineInteger = Union{Bool,Base.BitInteger}
const _MachineReal = Union{_MachineInteger,Float16,Float32,Float64}
_machine(T::Type) = isconcretetype(T) && T <: _MachineReal
_standard_storage(::Any) = false
_standard_storage(::Array) = true
_standard_storage(::BitArray) = true
_standard_index(::Any) = false
_standard_index(::_MachineInteger) = true
_standard_index(::Union{Base.OneTo{Int},UnitRange{Int},StepRange{Int,Int}}) = true
_standard_index(::Base.Slice{Base.OneTo{Int}}) = true
_standard_storage(x::SubArray) =
    _standard_storage(getfield(x, :parent)) && all(_standard_index, getfield(x, :indices))
# The LinearAlgebra extension adds the adjoint/transpose row-vector families.
_array_family(x::AbstractArray) =
    ndims(x) >= 1 && _standard_storage(x) && all(a -> a isa Base.OneTo{Int}, axes(x)) ?
        :standard_array : :unknown

"""
    value_info(x)

Extract type and axes at an input boundary, without reading array elements or
declaring their values constant. Custom arrays retain their facts but do not
acquire the standard-array family. No numerical operation is evaluated.
"""
value_info(@nospecialize(x)) = ValueInfo(type_bound=typeof(x))
value_info(x::Number) = scalar_info(typeof(x))
value_info(x::AbstractArray) = ValueInfo(typeof(x), eltype(x), axes(x), UnknownValue(), _array_family(x))

"""As `value_info(x)`, but explicitly declare `x` constant. Never mutates `x`."""
function known_info(@nospecialize(x))
    v = value_info(x)
    ValueInfo(v.julia_type, v.element_type, v.axes, KnownValue(x), v.family)
end

"""
Result of `infer_call`: `.value::ValueInfo`, `.status`, and `.reason::String`.
`:supported` means a rule applies, even if some extents remain unknown;
`:unknown` means missing coverage/information (possibly with partial facts);
`:incompatible` means a proved shape conflict. Facts describe successful returns
only. They do not prove purity, termination, or absence of bounds/shape errors.
"""
struct CallInfo
    value::ValueInfo
    status::Symbol
    reason::String
end
_supported(v::ValueInfo) = CallInfo(v, :supported, "")
_unknown(reason::String, v::ValueInfo=ValueInfo()) = CallInfo(v, :unknown, reason)
_incompatible(reason::String) = CallInfo(ValueInfo(), :incompatible, reason)

"""
    infer_call(f, args::Vector{ValueInfo}; kwargs=Pair{Symbol,ValueInfo}[]) -> CallInfo

Analyze a Julia call using only metadata. Every operand, including broadcast's
callable and keyword values, has the same representation. No numerical helper
or compiler inference is invoked. The covered operations are listed in the
README; unsupported cases return explicit unknown facts.

The original runtime operation must retain its bounds and shape checks. In
particular, broadcast facts may be exact *conditional on compatible axes*.
Rules describe the Base and LinearAlgebra methods of these functions (and
Statistics' or LogExpFunctions', when that extension is loaded); redefining
them invalidates the rules.
"""
function infer_call(@nospecialize(f), args::Vector{ValueInfo};
                    kwargs::Vector{Pair{Symbol,ValueInfo}}=Pair{Symbol,ValueInfo}[])
    _infer_call(f, args, kwargs)
end
_infer_call(@nospecialize(f), args::Vector{ValueInfo}, kwargs::Vector{Pair{Symbol,ValueInfo}}) =
    isempty(kwargs) ? _infer_call(f, args) :
        _unknown("keyword arguments have no metadata rule for this call")
_infer_call(@nospecialize(f), ::Vector{ValueInfo}) = _unknown("no metadata rule for this callable")

# ── families and result descriptors ─────────────────────────────────────

# :standard_array promises Base's one-based indexing and broadcasting. An
# adjoint/transpose of a vector indexes and broadcasts the same way, but Julia
# multiplies, adds and concatenates it as a row vector (`v' * w` is a scalar).
_is_scalar(v::ValueInfo) = v.family === :scalar
_machine_scalar(v::ValueInfo) = _is_scalar(v) && _machine(type_bound(v))
_row(v::ValueInfo) = v.family === :adjoint_vector || v.family === :transpose_vector
_array(v::ValueInfo) = (v.family === :standard_array || _row(v)) && something(value_rank(v), 0) >= 1
_vector(v::ValueInfo) = v.family === :standard_array && value_rank(v) == 1
_matrix(v::ValueInfo) = v.family === :standard_array && value_rank(v) == 2
_machine_operand(v::ValueInfo) = (_array(v) || _is_scalar(v)) && _machine(element_type(v))
# Row vectors of one kind, which several array methods keep as that kind.
_same_rows(vs) = _row(vs[1]) && all(v -> v.family === vs[1].family, vs)

_element_info(T::Type) = T <: Number ? scalar_info(T) : ValueInfo(type_bound=T)
_array_result(T::Type, axs::Tuple; container_type::Type) =
    ValueInfo(container_type, T, axs, UnknownValue(), :standard_array)
_row_result(kind::Symbol, T::Type, ax; container_type::Type=AbstractMatrix{T}) =
    ValueInfo(container_type, T, (Base.OneTo(1), ax), UnknownValue(), kind)
# Base materializes elementwise results as Arrays, packing Bool into BitArrays.
# Arithmetic on a wrapper such as a flipped matrix may keep the wrapper, so
# only operands of plain storage promise the materialized container.
_materialized(T::Type, N::Int) = T === Bool ? BitArray{N} : Array{T,N}
_plain(v::ValueInfo) = type_bound(v) <: Union{Array,BitArray,SubArray}
_elementwise_container(T::Type, N::Int, operands) =
    all(_plain, operands) ? _materialized(T, N) : AbstractArray{T,N}
_rebuilt(v::ValueInfo, T::Type) =
    _row(v) ? _row_result(v.family, T, value_axes(v)[2]) :
        _array_result(T, value_axes(v); container_type=_elementwise_container(T, value_rank(v), (v,)))

# ── axis algebra ────────────────────────────────────────────────────────

struct _AxisConflict end
const _CONFLICT = _AxisConflict()

# Axes that must be equal for the call to succeed (contractions, `+`,
# concatenated rows). A known length decides the result; otherwise a name
# does, since success implies the unknown or other named lengths equal it.
function _equal_axis(axs)
    known = nothing
    named = nothing
    for a in axs
        if a isa AbstractUnitRange
            known === nothing ? (known = a) : length(known) == length(a) || return _CONFLICT
        elseif a isa SymbolicAxis && named === nothing
            named = a
        end
    end
    known === nothing ? named : known
end

# One broadcast dimension. A known non-singleton length decides the successful
# result (0 with 1 is 0). Only one distinct name with singletons stays named:
# an unknown or second name may be the stretched singleton.
function _broadcast_axis(axs)
    known = nothing
    named = nothing
    ambiguous = false
    for a in axs
        if a isa AbstractUnitRange
            length(a) == 1 && continue
            known === nothing ? (known = a) : length(known) == length(a) || return _CONFLICT
        elseif a isa SymbolicAxis
            named === nothing ? (named = a) : named == a || (ambiguous = true)
        else
            ambiguous = true
        end
    end
    known !== nothing && return known
    ambiguous && return nothing
    named === nothing ? Base.OneTo(1) : named
end

# An operand's axis along dimension d. As in Base's axes(x, d), dimensions
# beyond the rank have length 1: a vector is one column and a scalar 1×1.
_operand_axis(v::ValueInfo, d::Int) = (axs = value_axes(v)::Tuple; d <= length(axs) ? axs[d] : Base.OneTo(1))

# Combine N dimensions of the operands' axes, each by the same rule.
function _combined_axes(combine, vs, N::Int)
    axs = map(d -> combine(Any[_operand_axis(v, d) for v in vs]), Tuple(1:N))
    any(a -> a === _CONFLICT, axs) ? _CONFLICT : axs
end

# The axis of a concatenation along one dimension: a single part keeps its
# axis (named or not); several parts are known only when every length is.
function _concatenated_axis(axs)
    length(axs) == 1 && return only(axs)
    n = 0
    for a in axs
        m = axis_length(a)
        m === nothing && return nothing
        n = Base.checked_add(n, m)
    end
    Base.OneTo(n)
end

# The single axis of `A[:]` and `vec(A)` (linear order). Known lengths multiply;
# a known zero empties it; one named axis among singletons keeps its name.
function _linear_axis(axs)
    n = 1
    rest = Any[]
    for a in axs
        m = axis_length(a)
        m == 0 && return Base.OneTo(0)
        m === nothing ? push!(rest, a) : (n = Base.checked_mul(n, m))
    end
    isempty(rest) && return Base.OneTo(n)
    length(rest) == 1 && n == 1 && only(rest) isa SymbolicAxis ? only(rest) : nothing
end

# ── scalar type algebra ─────────────────────────────────────────────────

# Type algebra is only applied to Base's closed primitive numeric families.
# No promote_op/return_type, exemplar arithmetic, or user promotion method runs.
# A rule gives the result's exact type or, where the operand values pick it
# (ifelse with branches of different types), the Union of the machine types
# the result may have; `nothing` means no rule.
_scalar_type(@nospecialize(f), ::Vector{Type}) = nothing
_scalar_result_type(@nospecialize(f), args::Vector{ValueInfo}) =
    _scalar_type(f, Type[element_type(v) for v in args])

# Julia lowers literal powers through literal_pow, whose negative-integer
# behavior differs from an ordinary ^ call. Inspect the explicit Val constant
# as data; do not specialize a metadata walker on its exponent parameter.
function _literal_exponent(v::ValueInfo)
    c = _constant(v)
    c isa Val || return nothing
    p = typeof(c).parameters[1]
    p isa _MachineInteger ? p : nothing
end
function _scalar_result_type(::typeof(Base.literal_pow), args::Vector{ValueInfo})
    length(args) == 3 && _constant(args[1]) === (^) || return nothing
    p = _literal_exponent(args[3])
    p === nothing && return nothing
    T = element_type(args[2])
    _machine(T) || return nothing
    T <: Integer && p < 0 ? Float64 : T
end

# Real scalar functions of one argument. The floating ones return Float64 for
# machine integers (Bool included) and keep Float16/32/64; abs keeps its
# argument's type (abs(true) === true).
const _FloatingUnary = Union{typeof(exp),typeof(expm1),typeof(log),typeof(log10),typeof(log1p),
                             typeof(sqrt),typeof(tanh)}
const _Unary = Union{_FloatingUnary,typeof(abs)}
const _Arithmetic = Union{typeof(+),typeof(-),typeof(*),typeof(/),typeof(^),_Unary}
_floating(T::Type) = T <: Integer ? Float64 : T
_unary_type(::Union{typeof(+),typeof(-)}, T::Type) = T === Bool ? Int : T
_unary_type(::Union{typeof(*),typeof(abs)}, T::Type) = T
_unary_type(::_FloatingUnary, T::Type) = _floating(T)
_binary_type(::Union{typeof(+),typeof(-)}, A::Type, B::Type) =
    A === Bool && B === Bool ? Int : promote_type(A, B)
_binary_type(::typeof(*), A::Type, B::Type) = promote_type(A, B)
_binary_type(::typeof(/), A::Type, B::Type) =
    A <: Integer && B <: Integer ? Float64 : promote_type(A, B)
_binary_type(::typeof(^), A::Type, B::Type) =
    B <: Integer ? A : promote_type(A, B)
# For machine reals, x*y + x*y promotes like x + y, including Bool widening.
_matprod_type(A::Type, B::Type) = _binary_type(+, A, B)

function _scalar_type(f::_Arithmetic, ts::Vector{Type})
    all(_machine, ts) || return nothing
    _arithmetic_type(f, ts)
end
function _arithmetic_type(f::Union{typeof(+),typeof(*)}, ts::Vector{Type})
    isempty(ts) && return nothing
    length(ts) == 1 && return _unary_type(f, ts[1])
    T = ts[1]
    for i in 2:length(ts)
        T = _binary_type(f, T, ts[i])
    end
    T
end
function _arithmetic_type(f::typeof(-), ts::Vector{Type})
    length(ts) == 1 && return _unary_type(f, ts[1])
    length(ts) == 2 ? _binary_type(f, ts[1], ts[2]) : nothing
end
_arithmetic_type(f::Union{typeof(/),typeof(^)}, ts::Vector{Type}) =
    length(ts) == 2 ? _binary_type(f, ts[1], ts[2]) : nothing
_arithmetic_type(f::_Unary, ts::Vector{Type}) =
    length(ts) == 1 ? _unary_type(f, ts[1]) : nothing

# Comparing two machine reals gives a Bool for every pair of types (Base
# compares mixed signed, unsigned and floating values exactly). One operand
# would instead build a Base.Fix2.
const _Comparison = Union{typeof(<),typeof(<=),typeof(>),typeof(>=),typeof(==),typeof(!=)}
_scalar_type(::_Comparison, ts::Vector{Type}) = length(ts) == 2 && all(_machine, ts) ? Bool : nothing

# Base's ifelse(::Bool, x, y) returns x or y itself, so branches of different
# types leave the result's type to the condition's value.
_scalar_type(::typeof(ifelse), ts::Vector{Type}) =
    length(ts) == 3 && ts[1] === Bool && _machine(ts[2]) && _machine(ts[3]) ? Union{ts[2],ts[3]} : nothing

# ── arithmetic: scalars, then the array methods of the same functions ───

# A scalar function's scalar call follows its type algebra; array operands
# use that function's array methods, if it has any. Extensions reuse this for
# their own scalar functions.
function _scalar_function_call(@nospecialize(f), args::Vector{ValueInfo})
    all(_is_scalar, args) || return _array_call(f, args)
    T = _scalar_result_type(f, args)
    T === nothing ? _unknown("no scalar rule for these operand types or arity") : _scalar_value(T)
end
# A Union result type is only a bound: the operand values pick one of its types.
_scalar_value(T::Type) = isconcretetype(T) ? _supported(scalar_info(T)) :
    _unknown("the result type depends on the operand values", scalar_info(T))
_infer_call(f::Union{_Arithmetic,_Comparison,typeof(ifelse)}, args::Vector{ValueInfo}) =
    _scalar_function_call(f, args)
_array_call(@nospecialize(f), ::Vector{ValueInfo}) =
    _unknown("this operation has no rule for array operands")

function _infer_call(f::typeof(Base.literal_pow), args::Vector{ValueInfo})
    length(args) == 3 && _is_scalar(args[2]) ||
        return _unknown("literal_pow requires a scalar base and known callable/exponent")
    T = _scalar_result_type(f, args)
    T === nothing ? _unknown("literal_pow requires Base.^, a machine-real base and a known integer Val") :
        _supported(scalar_info(T))
end

# Undotted `+`/`-` require equal axes (no singleton expansion) and equal rank.
# Row vectors of one kind stay row vectors; any other mix materializes.
function _array_call(f::Union{typeof(+),typeof(-)}, args::Vector{ValueInfo})
    all(_array, args) && all(_machine_operand, args) ||
        return _unknown("undotted +/- apply to standard machine-real arrays of equal shape")
    T = _arithmetic_type(f, Type[element_type(v) for v in args])
    T === nothing && return _unknown("no rule for this arity")
    length(args) == 1 && return _unary_array(f, args[1], T)
    N = value_rank(args[1])
    all(v -> value_rank(v) == N, args) || return _unknown("operands of different rank")
    axs = _combined_axes(_equal_axis, args, N)
    axs === _CONFLICT && return _incompatible("undotted +/- operands have different axes")
    _same_rows(args) && return _supported(_row_result(args[1].family, T, axs[2]))
    _supported(_array_result(T, axs; container_type=_elementwise_container(T, N, args)))
end

# Unary - materializes the negation (rows stay rows). Unary + broadcasts an
# Array (Bool becomes Int) but returns any other numeric array itself.
_unary_array(::typeof(-), a::ValueInfo, T::Type) = _supported(_rebuilt(a, T))
function _unary_array(::typeof(+), a::ValueInfo, T::Type)
    B, E = type_bound(a), element_type(a)
    B <: Array && return _supported(_array_result(T, value_axes(a); container_type=Array{T,value_rank(a)}))
    _row(a) || typeintersect(B, Array) === Union{} || E === T ||
        return _unknown("unary + of a Bool array depends on whether it is an Array")
    # Either result is an input-compatible container with the same elements.
    _supported(ValueInfo(B, E, value_axes(a), UnknownValue(), a.family))
end

# Both callers establish the machine-real boundary before any promotion.
function _scaled(f, a::ValueInfo, s::ValueInfo)
    T = _binary_type(f, element_type(a), element_type(s))
    # Bool scaling can materialize either Array or BitArray across supported
    # Julia versions. Its element type, axes and array family remain exact.
    T === Bool && !_row(a) && return _supported(_array_result(T, value_axes(a);
        container_type=AbstractArray{Bool,value_rank(a)}))
    _supported(_rebuilt(a, T))
end
function _array_call(f::typeof(/), args::Vector{ValueInfo})
    length(args) == 2 && _array(args[1]) && _is_scalar(args[2]) ||
        return _unknown("undotted / covers an array divided by a scalar")
    all(_machine_operand, args) || return _unknown("scaling requires machine-real operands")
    _scaled(f, args[1], args[2])
end

# The whole chain is checked at entry. Supported intermediates stay in
# the same machine-real family, so no pair needs a new operand vector.
function _product(a::ValueInfo, b::ValueInfo)
    A, B = element_type(a), element_type(b)
    _is_scalar(a) && _is_scalar(b) && return _supported(scalar_info(_binary_type(*, A, B)))
    _is_scalar(a) && return _scaled(*, b, a)
    _is_scalar(b) && return _scaled(*, a, b)
    # LinearAlgebra multiplies a vector or row as the matrix it stands for.
    # Two vectors, two rows and higher ranks have no covered product.
    if max(value_rank(a), value_rank(b)) > 2 || (_vector(a) && _vector(b)) || (_row(a) && _row(b))
        return _unknown("no product rule for these operand ranks")
    end
    _equal_axis((_operand_axis(a, 2), _operand_axis(b, 1))) === _CONFLICT &&
        return _incompatible("product inner dimensions differ")
    P, m, n = _matprod_type(A, B), _operand_axis(a, 1), _operand_axis(b, 2)
    if _row(a)
        _matrix(b) && return _supported(_row_result(a.family, P, n))
        return _dot_product(A, B)
    end
    _vector(b) && return _supported(_array_result(P, (m,); container_type=Vector{P}))
    # An outer product with a row vector is elementwise; with a one-row matrix
    # it is a matrix product.
    T = _vector(a) && _row(b) ? _binary_type(*, A, B) : P
    _supported(_array_result(T, (m, n); container_type=_materialized(T, 2)))
end

# The type for two Bool vectors differs across Julia versions and lengths (an
# empty dot product is Bool on Julia 1.10).
_dot_product(A::Type, B::Type) = A === Bool && B === Bool ?
    _unknown("Bool dot product type is version dependent",
             ValueInfo(type_bound=Integer, element_type=Integer, axes=())) :
    _supported(scalar_info(_matprod_type(A, B)))

# A row times a vector gives a scalar. In a chain, contracting it before
# the row meets a matrix changes both the shape and the axes that must agree.
function _array_call(::typeof(*), args::Vector{ValueInfo})
    length(args) >= 2 || return _unknown("a product needs at least two operands")
    # A later custom operand can select its own multi-argument method, so a
    # prefix's shape conflict says nothing about the complete call in that case.
    all(_machine_operand, args) || return _unknown("products require standard machine-real operands")
    result = _product_chain(args)
    length(args) > 2 && result.status === :supported && any(v -> element_type(v) === Bool, args) &&
        return _unknown("the element type of a chained product with Bool operands depends on its order",
                        ValueInfo(type_bound=Any, element_type=Number, axes=value_axes(result.value)))
    result
end

# Return the start of a suffix that LinearAlgebra contracts first where
# association affects the shape. A leading row has its own three-argument
# method. Longer calls use Base's left fold.
function _product_suffix(args::Vector{ValueInfo})
    n = length(args)
    if n == 4 && _vector(args[4])
        a, b, c, _ = args
        # A * B * (C * x) can expose a row in B or contract one in C.
        _matrix(a) && _row(b) && (_matrix(c) || _row(c)) && return 3
        (_matrix(a) || _row(a) || _is_scalar(a)) && _matrix(b) && _row(c) && return 3
    end
    # A * (r * x) and A * (r * x * s).
    (n == 3 || (n == 4 && _is_scalar(args[4]))) &&
        _matrix(args[1]) && _row(args[2]) && _vector(args[3]) && return 2
    nothing
end

function _product_chain(args::Vector{ValueInfo})
    i = _product_suffix(args)
    if i !== nothing
        tail = _product_chain(args[i:end])
        tail.status === :incompatible && return tail
        tail.status === :supported || return _unknown("an intermediate product has unknown metadata")
        return _product_chain(ValueInfo[args[1:i-1]; tail.value])
    end
    result = _product(args[1], args[2])
    for j in 3:length(args)
        result.status === :incompatible && return result
        # Partial facts describe this intermediate only. In particular a Bool
        # dot product is scalar, but multiplying it by an array is not.
        result.status === :supported || return _unknown("an intermediate product has unknown metadata")
        result = _product(result.value, args[j])
    end
    result
end

# ── shape functions ─────────────────────────────────────────────────────

function _infer_call(::typeof(length), args::Vector{ValueInfo})
    length(args) == 1 && (_array(args[1]) || _machine_scalar(args[1])) ||
        return _unknown("length covers standard arrays and machine-real scalars")
    _supported(scalar_info(Int))
end

_row_kind(::typeof(adjoint)) = :adjoint_vector
_row_kind(::typeof(transpose)) = :transpose_vector
# For real elements both are value-preserving flips: a vector becomes a row,
# a row returns its parent vector, and a matrix swaps its axes.
function _infer_call(f::Union{typeof(adjoint),typeof(transpose)}, args::Vector{ValueInfo})
    length(args) == 1 || return _unknown("adjoint/transpose take one operand")
    a = args[1]
    _machine_operand(a) || return _unknown("adjoint/transpose rules cover standard machine-real values")
    T = element_type(a)
    _is_scalar(a) && return _supported(a)
    axs = value_axes(a)
    _row(a) && return _supported(_array_result(T, (axs[2],); container_type=AbstractVector{T}))
    _vector(a) && return _supported(_row_result(_row_kind(f), T, axs[1]))
    _matrix(a) && return _supported(_array_result(T, reverse(axs); container_type=AbstractMatrix{T}))
    _unknown("adjoint/transpose of an array with rank above 2")
end

# ── indexing ────────────────────────────────────────────────────────────

_position(i::ValueInfo) =
    _machine_scalar(i) && type_bound(i) <: Integer && type_bound(i) !== Bool
_integer_array(i::ValueInfo) = _array(i) && _machine(element_type(i)) && element_type(i) <: Integer

@inline function _indexed_row(a::ValueInfo, ax)
    T = element_type(a)
    isconcretetype(T) && return _row_result(a.family, T, ax)
    _row_result(a.family, T, ax; container_type=AbstractMatrix{<:T})
end

# Julia's result has, per index, nothing for a position, the indexed axis for
# `:`, and the index array's own axes for an integer gather. A single index is
# linear over all axes. A Boolean mask selects a value-dependent count.
function _infer_call(::typeof(getindex), args::Vector{ValueInfo})
    length(args) >= 2 || return _unknown("getindex requires an array and indices")
    a = args[1]
    idx = args[2:end]
    _array(a) || return _unknown("indexing requires a standard Base array")
    T = element_type(a)
    # Int gathers preserve the row wrapper on every supported Julia version.
    # Other signed integers also preserve it in newer LinearAlgebra versions,
    # so their result cannot promise either the row or standard-array family.
    if _row(a) && length(idx) == 2 && type_bound(idx[1]) === Colon
        j = idx[2]
        type_bound(j) === Colon && return _supported(_indexed_row(a, value_axes(a)[2]))
        if _integer_array(j) && element_type(j) <: Signed
            value_rank(j) == 1 || return _unknown("a row gathered by a signed-integer array can change rank")
            element_type(j) === Int && return _supported(_indexed_row(a, value_axes(j)[1]))
            return _unknown("the family of a row gathered by non-Int signed integers is version dependent",
                ValueInfo(type_bound=AbstractMatrix{<:T}, element_type=T,
                          axes=(Base.OneTo(1), value_axes(j)[1])))
        end
    end
    if length(idx) == 1
        source = (_linear_axis(value_axes(a)),)
    elseif length(idx) == value_rank(a)
        source = value_axes(a)
    else
        return _unknown("indexing requires one linear index or one index per axis")
    end
    out = Any[]
    masked = false
    for (i, ax) in zip(idx, source)
        if _position(i)
            continue
        elseif type_bound(i) === Colon
            push!(out, ax)
        elseif _integer_array(i) && element_type(i) === Bool
            value_rank(i) == 1 || return _unknown("only Boolean vector masks are covered")
            masked = true
            push!(out, nothing)
        elseif _integer_array(i)
            append!(out, value_axes(i))
        else
            return _unknown("each index must be a machine integer, `:`, or a standard integer array")
        end
    end
    isempty(out) && return _supported(_element_info(T))
    # BitArray and views can select a different container; keep a sound bound.
    result = _array_result(T, Tuple(out); container_type=AbstractArray{<:T,length(out)})
    masked ? _unknown("Boolean-mask length is value dependent", result) : _supported(result)
end

# ── broadcast ───────────────────────────────────────────────────────────

function _broadcast_scalar(v::ValueInfo)
    # Base makes the literal_pow control arguments scalar-like via Ref.
    _machine_scalar(v) || _constant(v) === (^) || _literal_exponent(v) !== nothing
end

function _infer_call(::typeof(broadcast), args::Vector{ValueInfo})
    length(args) >= 2 || return _unknown("broadcast requires a callable and data operands")
    f = _constant(args[1])
    f isa UnknownValue && return _unknown("broadcast callable is not known")
    operands = args[2:end]
    all(v -> _array(v) || _broadcast_scalar(v), operands) ||
        return _unknown("broadcast container/scalar semantics are not established")
    T = _scalar_result_type(f, operands)
    arrays = filter(_array, operands)
    isempty(arrays) && return T === nothing ?
        _unknown("no scalar broadcast rule") : _scalar_value(T)
    N = maximum(value_rank, arrays)
    axs = _combined_axes(_broadcast_axis, arrays, N)
    axs === _CONFLICT && return _incompatible("broadcast axes are incompatible")
    E = _widened_eltype(T)
    # broadcast(f, ...) over row vectors of one kind (and scalars) returns that
    # row kind, whereas dot syntax materializes a Matrix; neither is promised.
    _same_rows(arrays) &&
        return _unknown("broadcast and dot syntax materialize row vectors differently",
                        ValueInfo(type_bound=AbstractMatrix{<:E}, element_type=E, axes=axs))
    T === nothing && return _unknown("broadcast element result type is unknown",
                                     _array_result(Any, axs; container_type=AbstractArray{<:Any,N}))
    isconcretetype(T) || return _unknown("the broadcast element type depends on the operand values",
                                         _array_result(E, axs; container_type=AbstractArray{<:E,N}))
    _supported(_array_result(T, axs; container_type=_materialized(T, N)))
end
# With a Union element result, Base allocates from the first element's type
# and widens with promote_typejoin as other types appear, so the result's
# eltype is one of the Union's types (Bool may still pack a BitArray) or
# their typejoin, which an empty result also takes.
_widened_eltype(::Nothing) = Any
_widened_eltype(T::Type) = isconcretetype(T) ? T : typejoin(Base.uniontypes(T)...)

# ── reductions ──────────────────────────────────────────────────────────

_sum_type(T::Type{Bool}) = Int
_sum_type(T::Type{<:Signed}) = sizeof(T) < sizeof(Int) ? Int : T
_sum_type(T::Type{<:Unsigned}) = sizeof(T) < sizeof(UInt) ? UInt : T
_sum_type(T::Type{<:AbstractFloat}) = T
const _Extremum = Union{typeof(minimum),typeof(maximum)}
const _Quantifier = Union{typeof(any),typeof(all)}
_reduction_type(::typeof(sum), T::Type) = _sum_type(T)
_reduction_type(::typeof(prod), T::Type) = _prod_type(T)
_reduction_type(::_Extremum, T::Type) = T
# These need Bool elements; `nothing` is no covered result.
_reduction_type(::typeof(count), T::Type) = T === Bool ? Int : nothing
_reduction_type(::_Quantifier, T::Type) = T === Bool ? Bool : nothing
_reduces_scalar(@nospecialize(f)) = false
_reduces_scalar(::Union{typeof(sum),typeof(prod),typeof(count),_Quantifier}) = true

# The covered keyword: an array's `dims`, known to be a positive Int or a tuple
# of them. Returns that value, or `nothing` for any other keywords.
function _known_dims(a::ValueInfo, kwargs::Vector{Pair{Symbol,ValueInfo}})
    _array(a) && length(kwargs) == 1 && first(kwargs[1]) === :dims || return nothing
    d = _constant(last(kwargs[1]))
    dim(x) = x isa Int && x >= 1
    dim(d) || d isa Tuple && all(dim, d) ? d : nothing
end

# Base allocates a `dims` reduction as similar(A, S, dims) and a scan as
# similar(A, S): for a standard array an Array, except that a Bool result over
# BitArray storage (or a view of it) is a BitArray. An abstract bound cannot
# tell those apart.
function _similar_container(a::ValueInfo, S::Type, N::Int)
    S === Bool || return Array{S,N}
    B = type_bound(a)
    B <: Array ? Array{Bool,N} : B <: BitArray ? BitArray{N} : AbstractArray{Bool,N}
end

# A full reduction is a scalar. With `dims`, each reduced axis that exists has
# length 1 and the rank is unchanged, as in Base and Statistics.
function _reduction_call(f, args::Vector{ValueInfo}, kwargs::Vector{Pair{Symbol,ValueInfo}})
    length(args) == 1 || return _unknown("only the single-argument reduction is covered")
    a = args[1]
    _machine_operand(a) && (_array(a) || _reduces_scalar(f)) ||
        return _unknown("this reduction requires standard machine-real operands")
    S = _reduction_type(f, element_type(a))
    S === nothing && return _unknown("this reduction requires Bool elements")
    isempty(kwargs) && return _supported(scalar_info(S))
    dims = _known_dims(a, kwargs)
    dims === nothing &&
        return _unknown("the only covered keyword is an array's dims, a known positive integer or tuple of them")
    axs = Any[value_axes(a)...]
    for d in dims
        d <= length(axs) && (axs[d] = Base.OneTo(1))
    end
    _supported(_array_result(S, Tuple(axs); container_type=_similar_container(a, S, length(axs))))
end
_infer_call(f::Union{typeof(sum),typeof(prod),typeof(count),_Quantifier,_Extremum}, args::Vector{ValueInfo},
            kwargs::Vector{Pair{Symbol,ValueInfo}}) = _reduction_call(f, args, kwargs)

# ── concatenation ───────────────────────────────────────────────────────

# Base's and LinearAlgebra's concatenation methods for standard arrays take
# the result's axes and container from the parts' axes and kinds alone; they
# never splice or inspect elements. So an array part of any element type keeps
# those facts. A scalar part must be machine-real, since another Number type
# may bring its own methods. Only the promoted element type needs every part
# to be machine-real; otherwise it is unknown (`nothing`), and the shape is
# kept with an `Any` bound, as for a broadcast without a scalar rule.
_concatenated_eltype(args::Vector{ValueInfo}) =
    all(v -> _machine(element_type(v)), args) ? mapreduce(element_type, promote_type, args) : nothing
_eltype_bound(C::UnionAll, T) = T === nothing ? C : C{T}
_concatenation(T, v::ValueInfo) = T === nothing ?
    _unknown("the concatenated element type requires machine-real parts", v) : _supported(v)

function _infer_call(::typeof(vcat), args::Vector{ValueInfo})
    isempty(args) && return _unknown("empty argument list has no vcat rule")
    all(v -> _vector(v) || _machine_scalar(v), args) ||
        return _unknown("vcat requires standard vectors and machine-real scalars")
    T = _concatenated_eltype(args)
    n = _concatenated_axis(Any[_operand_axis(v, 1) for v in args])
    _concatenation(T, _array_result(something(T, Any), (n,); container_type=_eltype_bound(AbstractVector, T)))
end

# hcat treats a scalar as 1×1 and a vector as one column; all parts need equal
# row counts. Rows of one kind with scalars stay that row kind (LinearAlgebra
# concatenates their parents); all scalars or any other mix give a matrix.
function _infer_call(::typeof(hcat), args::Vector{ValueInfo})
    isempty(args) && return _unknown("empty argument list has no hcat rule")
    all(v -> _array(v) && value_rank(v) <= 2 || _machine_scalar(v), args) ||
        return _unknown("hcat requires standard arrays of rank ≤ 2 and machine-real scalars")
    rows = _equal_axis(Any[_operand_axis(v, 1) for v in args])
    rows === _CONFLICT && return _incompatible("hcat operands have different row counts")
    cols = _concatenated_axis(Any[_operand_axis(v, 2) for v in args])
    T = _concatenated_eltype(args)
    E = something(T, Any)
    parts = filter(!_is_scalar, args)
    isempty(parts) &&
        return _concatenation(T, _array_result(E, (rows, cols); container_type=_eltype_bound(Matrix, T)))
    _same_rows(parts) && return _concatenation(T,
        _row_result(parts[1].family, E, cols; container_type=_eltype_bound(AbstractMatrix, T)))
    _concatenation(T, _array_result(E, (rows, cols); container_type=_eltype_bound(AbstractMatrix, T)))
end

# ── scans ───────────────────────────────────────────────────────────────

# cumsum/cumprod accumulate with Base.add_sum/mul_prod, which widen small
# integers as sum does; Bool sums are Int but Bool products stay Bool.
_prod_type(::Type{Bool}) = Bool
_prod_type(T::Type) = _sum_type(T)
_scan_type(::typeof(cumsum), T::Type) = _sum_type(T)
_scan_type(::typeof(cumprod), T::Type) = _prod_type(T)

# A scan keeps its operand's axes along every `dims`, including one beyond the
# rank (a copy). Only a vector may omit `dims`; Base requires it otherwise. A
# row vector stays a row of the same kind, since LinearAlgebra re-wraps
# similar(parent). Base iterates a scalar into a zero-dimensional Array.
function _infer_call(f::Union{typeof(cumsum),typeof(cumprod)}, args::Vector{ValueInfo},
                     kwargs::Vector{Pair{Symbol,ValueInfo}})
    length(args) == 1 || return _unknown("only the single-argument cumsum/cumprod is covered")
    a = args[1]
    _machine_operand(a) || return _unknown("cumsum/cumprod require standard machine-real operands")
    S = _scan_type(f, element_type(a))
    if isempty(kwargs)
        _is_scalar(a) && return _supported(ValueInfo(Array{S,0}, S, (), UnknownValue(), :unknown))
        _vector(a) || return _unknown("cumsum/cumprod of a row vector or an array of rank ≥ 2 require dims")
    else
        # Unlike a reduction's, a scan's `dims` tuple is a TypeError in Base.
        _known_dims(a, kwargs) isa Int ||
            return _unknown("the only covered keyword is an array's dims, a known positive integer")
    end
    _row(a) && return _supported(_row_result(a.family, S, value_axes(a)[2]))
    _supported(_array_result(S, value_axes(a); container_type=_similar_container(a, S, value_rank(a))))
end

# ── copies and rearrangements ───────────────────────────────────────────

# One array operand of machine-real elements, or `nothing`.
_only_array(args::Vector{ValueInfo}) =
    length(args) == 1 && _array(args[1]) && _machine(element_type(args[1])) ? args[1] : nothing

# An existing dimension: `dims` when given, else a vector's only one. Base
# requires `dims` otherwise.
function _known_dim(a::ValueInfo, kwargs::Vector{Pair{Symbol,ValueInfo}})
    isempty(kwargs) && return _vector(a) ? 1 : nothing
    d = _known_dims(a, kwargs)
    d isa Int && d <= value_rank(a) ? d : nothing
end

_infer_call(::typeof(identity), args::Vector{ValueInfo}) =
    length(args) == 1 && _machine_operand(args[1]) ? _supported(args[1]) :
        _unknown("identity covers one standard machine-real operand")

# Same axes in fresh standard storage. A copied or reversed row vector stays
# a row of its kind; a sorted one is a matrix.
_rearranged(a::ValueInfo) = _supported(_array_result(element_type(a), value_axes(a);
    container_type=_similar_container(a, element_type(a), value_rank(a))))
_same_kind(a::ValueInfo) = _row(a) ? _supported(_rebuilt(a, element_type(a))) : _rearranged(a)

function _infer_call(::typeof(copy), args::Vector{ValueInfo})
    length(args) == 1 && _machine_scalar(args[1]) && return _supported(args[1])
    a = _only_array(args)
    a === nothing ? _unknown("copy covers one standard machine-real operand") : _same_kind(a)
end
function _infer_call(::typeof(reverse), args::Vector{ValueInfo}, kwargs::Vector{Pair{Symbol,ValueInfo}})
    a = _only_array(args)
    a === nothing && return _unknown("reverse covers one standard machine-real array")
    isempty(kwargs) || _known_dim(a, kwargs) !== nothing ||
        return _unknown("the only covered keyword of reverse is dims, a known dimension of the array")
    _same_kind(a)
end
function _infer_call(::typeof(sort), args::Vector{ValueInfo}, kwargs::Vector{Pair{Symbol,ValueInfo}})
    a = _only_array(args)
    a === nothing && return _unknown("sort covers one standard machine-real array")
    # Base has no `dims` for a vector.
    _vector(a) == isempty(kwargs) && _known_dim(a, kwargs) !== nothing ||
        return _unknown("sort covers a vector, or a higher-rank array along a known dims")
    _rearranged(a)
end

# One element fewer along the dimension, and none for an empty one.
function _infer_call(::typeof(diff), args::Vector{ValueInfo}, kwargs::Vector{Pair{Symbol,ValueInfo}})
    a = _only_array(args)
    a === nothing && return _unknown("diff covers one standard machine-real array")
    d = _known_dim(a, kwargs)
    d === nothing && return _unknown("diff covers a vector, or an array along a known dims")
    n = axis_length(value_axes(a)[d])
    T = _binary_type(-, element_type(a), element_type(a))
    axs = Base.setindex(value_axes(a), n === nothing ? nothing : Base.OneTo(max(n - 1, 0)), d)
    _supported(_array_result(T, axs; container_type=Array{T,length(axs)}))
end

# Reshaping an Array or BitArray gives another one. A view or wrapper gives a
# lazy reshape, which is not standard storage.
function _reshaped(a::ValueInfo, axs::Tuple)
    T, N = element_type(a), length(axs)
    type_bound(a) <: Union{Array,BitArray} &&
        return _supported(_array_result(T, axs; container_type=_similar_container(a, T, N)))
    _unknown("reshaping a view or wrapper gives no standard storage",
             ValueInfo(type_bound=AbstractArray{T,N}, element_type=T, axes=axs))
end
function _infer_call(::typeof(vec), args::Vector{ValueInfo})
    a = _only_array(args)
    a === nothing && return _unknown("vec covers one standard machine-real array")
    _vector(a) && return _supported(a)
    _row(a) && return _infer_call(transpose, args)
    _reshaped(a, (_linear_axis(value_axes(a)),))
end
function _infer_call(::typeof(permutedims), args::Vector{ValueInfo})
    a = isempty(args) ? nothing : _only_array(args[1:1])
    a === nothing && return _unknown("permutedims covers a standard machine-real array")
    N = value_rank(a)
    length(args) == 1 && N == 1 && return _reshaped(a, (Base.OneTo(1), value_axes(a)[1]))
    perm = length(args) == 1 && N == 2 ? (2, 1) : length(args) == 2 ? _constant(args[2]) : nothing
    perm isa Union{Tuple{Vararg{Int}},Vector{Int}} && length(perm) == N && isperm(perm) ||
        return _unknown("permutedims covers a vector, a matrix, or a known permutation of the dimensions")
    T = element_type(a)
    _supported(_array_result(T, ntuple(d -> value_axes(a)[perm[d]], N); container_type=_similar_container(a, T, N)))
end
