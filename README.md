# OutputSignatures.jl

Describe a function's **output from numerical metadata without executing it**,
even when its operands do not exist yet.

```julia
infer_call(f, operands::Vector{ValueInfo}) # -> CallInfo
```

## Metadata queries

Every positional operand and keyword value uses a nonparametric `ValueInfo`.
Dimensions, constants, and operand counts are ordinary data, not Julia type
parameters. For example, analyze `sum(alpha .+ beta .* x .+ b[group])` without
constructing its intermediate arrays:

```julia
using OutputSignatures

alpha, beta = scalar_info(Float64), scalar_info(Float64)
x, b, group = vector_info(Float64, 10), vector_info(Float64, 3), vector_info(Int, 10)
gather = infer_call(getindex, ValueInfo[b, group]).value
scaled = infer_call(broadcast, ValueInfo[known_info(*), beta, x]).value
shifted = infer_call(broadcast, ValueInfo[known_info(+), alpha, scaled, gather]).value
result = infer_call(sum, ValueInfo[shifted])
type_bound(result.value)  # Float64
value_axes(result.value)  # ()
```

`CallInfo` contains `.value`, `.status`, and `.reason`. A supported rule returns
`:supported`, possibly with unknown extents. Missing rules or information return
`:unknown` with an explanation and any sound partial facts. A proved broadcast
shape conflict returns `:incompatible`. These facts describe **successful
returns**, not purity or freedom from exceptions. Keep the ordinary operation
and its bounds/shape checks; unknown facts disable only optimizations that need
those facts. For example, broadcasting unknown length with length 3 has length
3 on success, but the unknown operand must still be checked at runtime.

| Constructor/accessor | Meaning |
| --- | --- |
| `ValueInfo()` | Unknown type, rank, axes, and constant |
| `ValueInfo(; type_bound=Any, element_type=Any, axes=nothing)` | Explicit partial facts, without assuming operation semantics |
| `scalar_info(T)` | Numerical scalar with type bound `T` |
| `array_info(T, dims...; container_type=Array{T,N})` | Ordinary one-based Base array; each dim is a length, `SymbolicAxis`, or `nothing` |
| `vector_info(T, n=nothing; ...)`, `matrix_info(T, m=nothing, n=nothing; ...)` | `array_info` for rank 1 and 2 |
| `SymbolicAxis(name)` | A named axis of unavailable length, e.g. `SymbolicAxis(:(levels(g)))` |
| `value_info(x)` | Extract type/axes, without reading elements or asserting constant contents |
| `known_info(x)` | Explicit constant, including a callable, `:` or `nothing` |
| `type_bound(v)`, `element_type(v)` | Sound Julia type and element-type bounds |
| `value_axes(v)`, `value_rank(v)`, `value_length(v)` | Axes, rank, and length; unavailable facts are `nothing` |
| `axis_length(ax)` | A known axis's length, else `nothing` |
| `known_value(v)` | `KnownValue` with a `.value`, or `UnknownValue()` |

`axes=nothing`, `axes=()`, and `axes=(nothing,)` distinguish unknown rank,
rank zero, and a vector of unknown length. Type bounds distinguish a numerical
scalar from a zero-dimensional array. Known empty/singleton axes remain exact.
Array type bounds are covariant bounds where needed: unknown element type does
not imply an exact `Vector{Any}` container.

**Symbolic axes.** A `SymbolicAxis` names a dimension whose length is not
available yet, such as an unbound declaration's `levels(g)` or `axes(M, 2)`.
The name is ordinary data. Equal names denote the same axis and length;
different names may still have equal lengths. Rules carry names through
broadcasts, products, reductions, scans, indexing and concatenation:

```julia
N, L = SymbolicAxis(:N), SymbolicAxis(:(levels(g)))
X, b = matrix_info(Float64, N, L), vector_info(Float64, L)
value_axes(infer_call(*, ValueInfo[X, b]).value)     # (N,)
value_axes(infer_call(adjoint, ValueInfo[b]).value)  # (Base.OneTo(1), L)
value_axes(infer_call(getindex, ValueInfo[X, known_info(:), known_info(2)]).value)  # (N,)
```

Operations whose success requires equal axes (a product's inner dimension,
undotted `+`/`-`, `hcat` rows) let a known length decide the result, then a
name: success implies the other lengths equal it. Known unequal lengths are
`:incompatible`. Broadcasting is different because a length-1 axis
stretches: a symbolic axis may itself have length 1, so only a single
distinct name among singletons stays named. `n .+ n` is `n`, `n .+ 3` is 3,
but `n .+ p` and `n .+ unknown` have unknown length.

**Array type bounds.** If a vector may hold numbers or vectors, you can
describe its outer axis without knowing the element type or reading any cells.

```julia
n = SymbolicAxis(:(axes(t, 1)))
v = vector_info(Any, n; container_type=AbstractVector)
r = infer_call(broadcast, ValueInfo[known_info(sum), v])  # sum.(v)
r.status                     # :unknown
element_type(r.value)        # Any
value_axes(r.value) == (n,)  # true
```

This bound includes both `Vector{Float64}` and `Vector{Vector{Float64}}`.
The default `vector_info(Any, n)` describes exactly `Vector{Any}`, which
includes neither. For a narrower bound, use
`vector_info(Real, n; container_type=AbstractVector{<:Real})`.
The same rule applies at any rank.
For nonconcrete `T`, the container must be a subtype of `AbstractArray{<:T,N}`.
For concrete `T`, it must be a subtype of `AbstractArray{T,N}`.

All three array constructors assert **standard Base indexing and broadcast
semantics** separately from the Julia type bound. Use
`container_type=AbstractArray{T,N}` for an unavailable ordinary view with
element type `T`. For arbitrary custom arrays, use `value_info(x)`. It
recognizes dense and bit arrays, ordinary `SubArray` views of Base arrays with
scalar/range/slice indices, and (with LinearAlgebra loaded) their adjoints and
transposes. Custom arrays retain type/axes facts but receive no
standard-family claim. The adjoint or transpose of a vector is tracked as a
row vector, because Julia multiplies, adds and concatenates it differently
from a 1×n `Matrix` (`v' * w` is a scalar).

Rules cover Base machine integers (including `Bool`) and `Float16/32/64`:

- scalar `+`, `-`, `*`, `/`, `^`, `exp`, `expm1`, `log`, `log10`, `log1p`,
  `sqrt`, `tanh`, `abs`, and their broadcasts over standard arrays of any
  rank; with the LogExpFunctions extension also `logistic` and two-argument
  `logaddexp`;
- the comparisons `<`, `<=`, `>`, `>=`, `==`, `!=` of two scalars (a `Bool`),
  `ifelse` with a `Bool` condition and scalar branches, and their broadcasts
  (a `Bool` broadcast over arrays is a `BitArray`);
- Julia's `Base.literal_pow` for a known `^` and integer `Val` exponent;
- indexing: one linear index or one index per axis. Use `:` (`known_info(:)`),
  a non-Boolean machine integer or standard array of such integers, or a
  Boolean vector mask. A mask leaves the selected length unknown. For a row
  `r` and a signed integer vector `j` with element type other than `Int`,
  `r[:, j]` keeps element and shape bounds but returns `:unknown` because
  Julia versions differ on whether it stays a row. A higher-rank signed
  index array also leaves the result rank unknown;
- `length`, `adjoint`, `transpose`;
- `*` for scalar × array, matrix–vector, matrix–matrix, row-vector products
  (dot, row × matrix, outer products) and chains of these. For an ordinary
  matrix `A`, row `r` and vector `x`, Julia groups `A * r * x` as
  `A * (r * x)`, which scales `A`. Pass all three operands to one
  `infer_call`. Explicit `(A * r) * x` needs two calls and produces a
  vector when the dimensions agree;
- undotted array `+`/`-` and array `/` scalar;
- `sum`, `prod`, `minimum`, `maximum`, the `Bool` reductions `count`, `any`
  and `all`, and with the Statistics extension `mean`, `median`, `std` and
  `var`, fully or over known `dims` (`median` needs at least one, all existing);
- `identity`, `copy`, `reverse`, `sort` and `diff`. A copied or reversed row
  vector stays a row. Above rank one, `sort` and `diff` require one known
  dimension. For a vector, omit `dims` on `sort`;
- `vec` and `permutedims`. `vec` preserves a vector and unwraps a row.
  When a view or wrapper needs a lazy reshape, the result keeps its element
  type and axes but has status `:unknown`;
- with the LinearAlgebra extension `dot` of two vectors, `norm` and `diag`,
  and with Statistics `quantile(v, p)` for one or a vector of probabilities.
  Its element type depends on both arguments: `quantile(Float32[0, 1], 0.25)`
  is a `Float64`, and a `Float32` probability keeps `Float32`;
- `cumsum`/`cumprod`, which keep their operand's axes: a vector with or
  without `dims`, and any standard array or row vector over a known integer
  `dims` (a row vector stays a row). Julia iterates a scalar operand into a
  zero-dimensional `Array`, which is what they describe;
- `vcat` of scalars/vectors and `hcat` of scalars, vectors and matrices.
  Their axes and container family follow from the parts' axes and kinds
  alone, so an array part of any element type keeps them (for example the
  broadcast of a function without a scalar rule). The element type needs
  machine-real parts; otherwise the result is `:unknown` with element type
  `Any`. Scalar parts must be machine-real.

Arithmetic rules account for Boolean results, integer-power typing,
`sum`/`prod`/`cumsum`/`cumprod` widening and LinearAlgebra's product element type.
Boolean scalar scaling allows both ordinary arrays and `BitArray`s, while
keeping exact element, shape and array-family facts.
Floating functions (and `mean`/`median`/`std`/`var`/`norm`) return `Float64` for machine
integers and `Bool` and keep `Float16/32/64`; `abs`, `minimum` and `maximum`
keep the element type, and a `Bool` `minimum`/`maximum` over `dims` of a
`BitArray` (or a view of one) stays a `BitArray`. `logaddexp` returns the
floating type of its promoted operands. The closed primitive family
is the boundary where these Base rules apply; custom numerical types require
their own justified rules, not guessed promotion. Where Julia's own result
type depends on the Julia version or on runtime sizes, the fact stays unknown:
the dot product of two `Bool` vectors, and the element type of a chained
product with `Bool` operands. `ifelse` returns one of its branches itself, so
with branches of different types the condition's value picks the result's
type: the result is `:unknown` with `scalar_info(Union{A,B})`, and its
broadcast over arrays keeps the axes with element type bound `typejoin(A, B)`,
because Base widens that result from its values (`ifelse.([true, false], 1,
2.0)` is a `Vector{Real}`). `broadcast(+, v', 1)` returns a row vector
whereas `v' .+ 1` returns a `Matrix`, so a broadcast over row vectors and
scalars only keeps partial facts.
Literal powers retain Julia's special semantics: `Int8[2] .^ -1` produces
`Vector{Float64}`, whereas `broadcast(^, Int8[2], -1)` throws. Describe the
former with `infer_call(broadcast, ValueInfo[known_info(Base.literal_pow),
known_info(^), vector_info(Int8, 1), known_info(Val(-1))])`. A scalar literal
power uses `infer_call(Base.literal_pow, ValueInfo[known_info(^),
scalar_info(Int8), known_info(Val(-1))])`. The exponent is an explicitly supplied
Julia value, never an exponent parameter on a descriptor or traversal.
Custom helpers are never run, even inside broadcast; broadcast can retain axes
while its element result remains unknown. No Julia compiler inference is used.

Keywords have the same descriptor convention,
`kwargs=Pair{Symbol,ValueInfo}[:dims => known_info(1)]`. The reductions listed
with `dims` accept a known positive `Int` or tuple of them. Scans take one
positive `Int`. For `reverse`, `sort` and `diff`, a supplied `dims` must name
one existing dimension. Other keywords, structured returns, arithmetic
between dimension names (`n + p`) and general control flow return unknown.
Rules assume the documented Base methods have not been redefined. Known mutable
constants and boundary shapes must remain valid for the analysis using them.

## Allocating a buffer

Since 0.2.0, callers that used `output_signature` or `alloc_output` can
query `infer_call` and allocate their own storage. This example prepares
a buffer for a sorted vector without running the sort.

```julia
using OutputSignatures

x = [3.0, 1.0, 2.0]
result = infer_call(sort, ValueInfo[value_info(x)])
v = result.value
buffer = if result.status === :supported && type_bound(v) <: AbstractVector &&
            value_length(v) !== nothing
    similar(x, element_type(v), value_axes(v))
end
```

The guard leaves `buffer` as `nothing` when the required facts are missing.
A supported vector can still have an unknown length. A scalar has length
one but needs no array buffer. Check the destination requirements of the
operation that will fill the buffer.

## Compiler migration plan

ReactiveKernels (RK) uses `infer_call` for numerical facts while traversing
expressions. It handles dependencies, effects, aliasing, runtime guards and
code generation. ReactiveKernelsPPL (RKPPL) already carries a `ValueInfo`
in each `_PointwiseValue` and tracks dependence on sampled values separately.
It interprets distributions and observation axes. In the first example,
`b[group]` has the axes of `group`, but equal lengths alone cannot establish
which observations two vectors refer to.

Extend this integration one operation at a time.

1. Identify a missing numerical fact or a duplicated rule. Add the rule
   here and remove any corresponding numerical copy in the consumer as
   part of the migration. Check the [changelog](CHANGELOG.md) against the
   version the consumer resolves.
2. Keep unknown facts explicit. An opaque helper can have a declared
   signature or remain partial. Never run it to discover its shape.
   Keep lengths, constants, argument counts and expression trees out of
   descriptor type parameters. Specialize at the final RK compilation step.
3. Check values and Enzyme gradients on the affected consumer path. In
   the same environment, compare graph construction, preparation, first
   evaluation and first gradient across expression counts and data lengths.
   Check specialization and generated code size. A longer observation
   vector should not unroll into a larger program.

## License

MIT — see [LICENSE](LICENSE).
