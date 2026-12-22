module OutputSignaturesLinearAlgebraExt

import OutputSignatures: _standard_storage, _array_family, _infer_call, _reduction_type, _reduces_scalar
using OutputSignatures: ValueInfo, element_type, value_axes, value_rank, axis_length, _vector, _machine_operand,
    _only_array, _equal_axis, _CONFLICT, _unknown, _incompatible, _supported, _dot_product, _reduction_call,
    _floating, _array_result, _similar_container
import LinearAlgebra
using LinearAlgebra: Adjoint, Transpose

# Input boundary: an adjoint/transpose of standard storage indexes and
# broadcasts like it; a flipped vector is additionally a row vector.
_standard_storage(x::Union{Adjoint,Transpose}) = _standard_storage(parent(x))
_array_family(x::Adjoint{<:Any,<:AbstractVector}) = _row_family(x, :adjoint_vector)
_array_family(x::Transpose{<:Any,<:AbstractVector}) = _row_family(x, :transpose_vector)
_row_family(x, kind::Symbol) =
    _standard_storage(parent(x)) && axes(parent(x), 1) isa Base.OneTo{Int} ? kind : :unknown

# The operands of dot need equal axes, as in a product.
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
