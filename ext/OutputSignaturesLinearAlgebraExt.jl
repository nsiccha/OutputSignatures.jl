module OutputSignaturesLinearAlgebraExt

import OutputSignatures: output_size, output_eltype, output_signature
using OutputSignatures: value_info, infer_call, ValueInfo, value_rank, element_type
using OutputSignatures: inferred_eltype, _floating_eltype
import OutputSignatures: _standard_storage, _array_family, _infer_call, _reduction_type, _reduces_scalar
using OutputSignatures: value_axes, axis_length, _vector, _machine_operand, _only_array, _equal_axis, _CONFLICT,
    _unknown, _incompatible, _supported, _dot_product, _reduction_call, _floating, _array_result, _similar_container
import LinearAlgebra
using LinearAlgebra: Adjoint, Transpose

# A*B / A*v: the textbook shape rule, (m,k)*(k,n)->(m,n) or (m,k)*(k,)->(m,).
# `matprod` is the (non-public) x*y + x*y whose inferred type LinearAlgebra
# allocates its own result with; the operands' promoted type can differ from it.
output_size(::typeof(*), sizeA::Tuple{Int,Int}, B::AbstractMatrix) = (sizeA[1], size(B, 2))
output_size(::typeof(*), sizeA::Tuple{Int,Int}, ::AbstractVector) = (sizeA[1],)
output_eltype(::typeof(*), TA::Type, B::AbstractVecOrMat) =
    inferred_eltype(LinearAlgebra.matprod, TA, eltype(B))

# Size alone cannot distinguish a row from a one-row matrix.
const _Row = Union{Adjoint{<:Any,<:AbstractVector},Transpose{<:Any,<:AbstractVector}}
function output_signature(::typeof(*), r::_Row, v::AbstractVector)
    dot = infer_call(*, ValueInfo[value_info(r), value_info(v)])
    value_rank(dot.value) == 0 || throw(ArgumentError(dot.reason))
    (; size=(), eltype=element_type(dot.value))
end

# LinearAlgebra gathers from the parent and flips the result, but signed
# non-Int arrays do so only on some versions. Both paths give a vector index
# the same size; for a matrix index they differ.
function output_signature(::typeof(getindex), r::_Row, ::Colon, j::AbstractArray{<:Signed})
    j isa Union{AbstractVector,AbstractMatrix{Int}} ||
        throw(ArgumentError("no portable shape for a row gathered by this signed index array"))
    (; size=j isa AbstractVector ? (1, length(j)) : reverse(size(j)), eltype=eltype(r))
end

# dot(u, v): a scalar, the sum of the elements' own dot products.
output_size(::typeof(LinearAlgebra.dot), ::Tuple, ::AbstractVector) = ()
function output_eltype(::typeof(LinearAlgebra.dot), Tu::Type, v::AbstractVector)
    T = inferred_eltype(LinearAlgebra.dot, Tu, eltype(v))
    inferred_eltype(+, T, T)
end

# norm(v): scalar, always real (norm of a complex vector is a real number).
output_size(::typeof(LinearAlgebra.norm), ::Tuple) = ()
output_eltype(f::typeof(LinearAlgebra.norm), T::Type) = _floating_eltype(f, T)

# diag(A): the main diagonal, length min(m,n); same eltype as the input.
output_size(::typeof(LinearAlgebra.diag), sizeA::Tuple{Int,Int}) = (min(sizeA...),)
output_eltype(::typeof(LinearAlgebra.diag), T::Type) = T

# Metadata input boundary: an adjoint/transpose of standard storage indexes and
# broadcasts like it; a flipped vector is additionally a row vector.
_standard_storage(x::Union{Adjoint,Transpose}) = _standard_storage(parent(x))
_array_family(x::Adjoint{<:Any,<:AbstractVector}) = _row_family(x, :adjoint_vector)
_array_family(x::Transpose{<:Any,<:AbstractVector}) = _row_family(x, :transpose_vector)
_row_family(x, kind::Symbol) =
    _standard_storage(parent(x)) && axes(parent(x), 1) isa Base.OneTo{Int} ? kind : :unknown

# Metadata rules. The operands of dot need equal axes, as in a product.
function _infer_call(::typeof(LinearAlgebra.dot), args::Vector{ValueInfo})
    length(args) == 2 && all(v -> _vector(v) && _machine_operand(v), args) ||
        return _unknown("dot covers two standard machine-real vectors")
    _equal_axis((value_axes(args[1])[1], value_axes(args[2])[1])) === _CONFLICT &&
        return _incompatible("dot operands have different lengths")
    _dot_product(element_type(args[1]), element_type(args[2]))
end
_reduction_type(::typeof(LinearAlgebra.norm), T::Type) = _floating(T)
_reduces_scalar(::typeof(LinearAlgebra.norm)) = true
_infer_call(f::typeof(LinearAlgebra.norm), args::Vector{ValueInfo}) =
    _reduction_call(f, args, Pair{Symbol,ValueInfo}[])
function _infer_call(::typeof(LinearAlgebra.diag), args::Vector{ValueInfo})
    a = _only_array(args)
    a !== nothing && value_rank(a) == 2 || return _unknown("diag covers one standard machine-real matrix")
    T = element_type(a)
    _supported(_array_result(T, (_shorter_axis(value_axes(a)...),); container_type=_similar_container(a, T, 1)))
end
# Two equal names are that length. Otherwise both lengths must be known, but
# nothing is shorter than an empty axis.
function _shorter_axis(x, y)
    m, n = axis_length(x), axis_length(y)
    (m === 0 || n === 0) && return Base.OneTo(0)
    m === nothing || n === nothing ? (x == y ? x : nothing) : Base.OneTo(min(m, n))
end

end # module
