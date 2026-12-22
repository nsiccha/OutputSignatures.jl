module OutputSignaturesStatisticsExt

import OutputSignatures: output_size, output_eltype, output_signature
using OutputSignatures: element_type, value_axes, scalar_info, _vector, _is_scalar, _machine_operand, _unknown,
    _supported, _array_result, _known_dims, value_rank
using OutputSignatures: ValueInfo, _floating, _floating_eltype, _MachineReal, _standard_storage
import OutputSignatures: _infer_call, _reduction_call, _reduction_type
import Statistics

# quantile(v, p::AbstractVector) → length(p) values — the textbook case where the
# output SIZE is a runtime value only `p` knows, independent of length(v).
output_size(::typeof(Statistics.quantile), _insize::Tuple, p::AbstractVector) = (length(p),)

# Statistics interpolates with a weight computed from the probability and an
# Int index. For primitive reals its arithmetic promotes T, P and Int; neither
# integer data nor integer probabilities inherently make a floating result.
# Other types use the allocation API's opt-in inference, never a pilot call.
_quantile_eltype(::Type, ::Type) = nothing
_quantile_eltype(::Type{T}, ::Type{P}) where {T<:_MachineReal,P<:_MachineReal} =
    isconcretetype(T) && isconcretetype(P) ? promote_type(T, P, Int) : nothing

# A scalar probability requests a single quantile.
output_size(::typeof(Statistics.quantile), _insize::Tuple, ::Number) = ()
const _Probability = Union{Number,AbstractVector}
_probability_type(p::Number) = typeof(p)
_probability_type(p::AbstractVector) = eltype(p)
function output_eltype(::typeof(Statistics.quantile), T::Type, p::_Probability)
    E = _quantile_eltype(T, _probability_type(p))
    E === nothing && throw(ArgumentError("quantile inference needs the input container, use output_signature"))
    E
end

function output_signature(f::typeof(Statistics.quantile), x, p::_Probability)
    # Either container can specialize quantile even for primitive elements.
    E = if _standard_storage(x) && (p isa Number || _standard_storage(p))
        _quantile_eltype(eltype(x), _probability_type(p))
    end
    if E === nothing
        R = Base.promote_op(f, typeof(x), typeof(p))
        # A wide bound (including Any for heterogeneous input) is fine.
        # Reject methods whose return type contradicts the declared shape.
        expected = p isa Number ? Number : AbstractVector
        typeintersect(R, expected) === Union{} &&
            throw(ArgumentError("no compatible return inferred for these quantile arguments"))
        E = p isa Number ? R : eltype(R)
    end
    (; size=output_size(f, size(x), p), eltype=E)
end

# mean/std/var/median: full reduction to a scalar.
const _Moment = Union{typeof(Statistics.mean),typeof(Statistics.std),typeof(Statistics.var)}
const _Summary = Union{_Moment,typeof(Statistics.median)}
output_size(::_Summary, ::Tuple) = ()
output_eltype(f::_Summary, T::Type) = _floating_eltype(f, T)

# Metadata: these reduce like sum (fully, or along known `dims`). Their
# floating result keeps Float16/32/64 and turns machine integers into Float64.
_reduction_type(::_Summary, T::Type) = _floating(T)
_infer_call(f::_Moment, args::Vector{ValueInfo}, kwargs::Vector{Pair{Symbol,ValueInfo}}) =
    _reduction_call(f, args, kwargs)
# median works on slices, so unlike a sum it has no result along a dimension
# the array lacks.
function _infer_call(f::typeof(Statistics.median), args::Vector{ValueInfo}, kwargs::Vector{Pair{Symbol,ValueInfo}})
    dims = isempty(args) ? nothing : _known_dims(args[1], kwargs)
    dims !== nothing && any(d -> d > value_rank(args[1]), dims) &&
        return _unknown("median requires existing dims")
    _reduction_call(f, args, kwargs)
end

# One value per probability, whatever the data's length.
function _infer_call(::typeof(Statistics.quantile), args::Vector{ValueInfo})
    length(args) == 2 && _vector(args[1]) && (_vector(args[2]) || _is_scalar(args[2])) &&
        all(_machine_operand, args) ||
        return _unknown("quantile covers a standard machine-real vector and a real or vector of probabilities")
    v, p = args
    E = _quantile_eltype(element_type(v), element_type(p))
    _supported(_is_scalar(p) ? scalar_info(E) : _array_result(E, value_axes(p); container_type=Vector{E}))
end

end # module
