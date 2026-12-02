module OutputSignaturesStatisticsExt

import OutputSignatures: output_size, output_eltype
using OutputSignatures: ValueInfo, _floating, _MachineReal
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
function output_eltype(::typeof(Statistics.quantile), T::Type, p::AbstractVector)
    E = _quantile_eltype(T, eltype(p))
    E === nothing ? eltype(Base.promote_op(Statistics.quantile, Vector{T}, typeof(p))) : E
end

# quantile(v, p::Number) → a single scalar. A scalar `p` needs its own rule;
# the `AbstractVector` method above does not apply.
output_size(::typeof(Statistics.quantile), _insize::Tuple, ::Number) = ()
function output_eltype(::typeof(Statistics.quantile), T::Type, p::Number)
    E = _quantile_eltype(T, typeof(p))
    E === nothing ? Base.promote_op(Statistics.quantile, Vector{T}, typeof(p)) : E
end

# mean/std/var/median: full reduction to a scalar, always floating-point.
output_size(::typeof(Statistics.mean), ::Tuple) = ()
output_eltype(::typeof(Statistics.mean), T::Type) = float(T)
output_size(::typeof(Statistics.std), ::Tuple) = ()
output_eltype(::typeof(Statistics.std), T::Type) = real(float(T))
output_size(::typeof(Statistics.var), ::Tuple) = ()
output_eltype(::typeof(Statistics.var), T::Type) = real(float(T))
output_size(::typeof(Statistics.median), ::Tuple) = ()
output_eltype(::typeof(Statistics.median), T::Type) = float(T)

# Metadata: mean/std/var reduce like sum (fully, or along known `dims`). Their
# floating result keeps Float16/32/64 and turns machine integers into Float64.
const _Moment = Union{typeof(Statistics.mean),typeof(Statistics.std),typeof(Statistics.var)}
_reduction_type(::_Moment, T::Type) = _floating(T)
_infer_call(f::_Moment, args::Vector{ValueInfo}, kwargs::Vector{Pair{Symbol,ValueInfo}}) =
    _reduction_call(f, args, kwargs)

end # module
