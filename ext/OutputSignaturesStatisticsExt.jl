module OutputSignaturesStatisticsExt

using OutputSignatures: ValueInfo, element_type, value_axes, value_rank, scalar_info, _vector, _is_scalar,
    _machine_operand, _unknown, _supported, _array_result, _known_dims, _floating
import OutputSignatures: _infer_call, _reduction_call, _reduction_type
import Statistics

const _Moment = Union{typeof(Statistics.mean),typeof(Statistics.std),typeof(Statistics.var)}
const _Summary = Union{_Moment,typeof(Statistics.median)}

# These reduce like sum (fully, or along known `dims`). Their floating result
# keeps Float16/32/64 and turns machine integers into Float64.
_reduction_type(::_Summary, T::Type) = _floating(T)
_infer_call(f::_Moment, args::Vector{ValueInfo}, kwargs::Vector{Pair{Symbol,ValueInfo}}) =
    _reduction_call(f, args, kwargs)
# median works on slices, so unlike a sum it has no result along a dimension
# the array lacks, or over no dimension at all (`dims=()`).
function _infer_call(f::typeof(Statistics.median), args::Vector{ValueInfo}, kwargs::Vector{Pair{Symbol,ValueInfo}})
    dims = isempty(args) ? nothing : _known_dims(args[1], kwargs)
    dims !== nothing && (isempty(dims) || any(>(value_rank(args[1])), dims)) &&
        return _unknown("median requires existing dims")
    _reduction_call(f, args, kwargs)
end

# One value per probability, whatever the data's length. Statistics
# interpolates with a weight computed from the probability and an Int index, so
# neither integer data nor integer probabilities make a floating result.
function _infer_call(::typeof(Statistics.quantile), args::Vector{ValueInfo})
    length(args) == 2 && _vector(args[1]) && (_vector(args[2]) || _is_scalar(args[2])) &&
        all(_machine_operand, args) ||
        return _unknown("quantile covers a standard machine-real vector and a real or vector of probabilities")
    v, p = args
    E = promote_type(element_type(v), element_type(p), Int)
    _supported(_is_scalar(p) ? scalar_info(E) : _array_result(E, value_axes(p); container_type=Vector{E}))
end

end # module
