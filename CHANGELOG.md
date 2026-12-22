# Changelog

All notable changes to OutputSignatures.jl are documented here, newest first.

Every landing that adds or changes public API (an export, a keyword, a method,
or documented behaviour a dependant can rely on, such as a new `infer_call`
rule) bumps the patch digit in `Project.toml` and adds its entry under a new
heading at the top of this file. An entry that breaks something a dependant
relies on says **Breaking:** and what to change. The minor digit, the breaking
one in [semantic versioning](https://semver.org/) before 1.0, has not moved
yet. A package that relies on a rule states the version that added it as its
floor, for example `[compat] OutputSignatures = "0.1.6"`. An environment that
pins an older OutputSignatures commit is then refused when it resolves,
instead of getting `:unknown` facts at run time.

## 0.2.0

**Breaking:** the allocation functions are removed: `output_size`,
`output_eltype`, `output_signature`, `alloc_output`, `broadcast_size`,
`broadcast_eltype`, `broadcast_signature`, `alloc_broadcast` and the unexported
`inferred_eltype`. `infer_call` covers the same functions for standard arrays
of machine reals.

Two abilities have no replacement here. Nothing returns a buffer: allocate
with `similar` from a `:supported` result. Other element types, such as
rationals or units, are `:unknown` instead of using Julia's inference.

## 0.1.12

`infer_call` covers sixteen more functions, for standard arrays of machine
reals:

- `prod`, and `count`, `any`, `all` of `Bool`s, fully or over known `dims`;
- `identity`, `copy`, `reverse`, `sort`, `diff`, `vec` and `permutedims`;
- with LinearAlgebra, `dot` of two vectors, `norm` and `diag`;
- with Statistics, `median` and `quantile`.

Reshaping a view or wrapper with `vec` or `permutedims` keeps the element type
and axes but is `:unknown`, because the lazy result is not standard storage.

## 0.1.11

- `output_eltype`, `output_signature` and `alloc_output` give the element type
  Julia returns where it is not the promoted or floating type of the input.
  Matrix products and `dot` follow the product's own type, as with units or
  vector elements. `mean`, `median` and `var` of rationals stay rational
  instead of being rounded into a `Float64` buffer. Abstract element types
  such as `Real` and `Any` give a bound that holds every result.
- An operation that has no method for the element type, such as `sum` of
  strings, raises `ArgumentError` instead of declaring `Union{}`.
- `inferred_eltype` accepts one type per argument.
- `infer_call` returns the same facts as before. The reasons for an
  uncovered keyword of a reduction or scan are now one message.

## 0.1.10

- `output_signature` and `alloc_output` now account for custom data and
  probability containers that specialize `quantile` even when their elements
  are machine reals. This prevents narrowing a method's result in the buffer.
- Product and scaling metadata queries check the operands once. The
  left-to-right product loop no longer copies the remaining factors.

## 0.1.9

- `infer_call` follows Julia's grouping of `A * r * x` and related
  four-operand products. A row contracted with a vector scales the
  matrix, preserving both of its axes.
- **Breaking:** pass rows directly to `output_signature` or `alloc_output`.
  A row times a vector now gets a scalar buffer. Gathering columns with
  an `Int` matrix reverses the index dimensions. Unproved row products
  and signed gathers without a portable shape raise `ArgumentError`.
  The size-only rules still describe ordinary matrices.
- **Breaking:** quantile inference uses the supplied data container so
  a view retains its method's precision. When inference is needed, replace
  `output_eltype(quantile, T, p)` with `output_signature(quantile, v, p).eltype`.
  The type-only query now raises `ArgumentError` in those cases.

## 0.1.8

- Boolean scalar scaling keeps exact element and shape facts while allowing
  either an ordinary array or a `BitArray`, matching current Julia behavior.
- **Breaking:** gathering a row with a non-`Int` signed-integer vector returns
  `:unknown` with element and shape bounds. Julia versions differ on whether
  the result keeps its row wrapper, so consumers must not treat it as a
  standard matrix. Higher-rank signed gathers also return `:unknown` because
  the result rank can differ. Ordinary `Int` vector gathers remain supported.

## 0.1.7

- Correct product-chain metadata: partial facts about an intermediate product
  no longer describe the entire chain. All operands must satisfy the standard
  machine-real boundary before a prefix's shape conflict is reported.
- Array-division metadata checks that boundary before computing promotion, so
  queries do not invoke custom numerical promotion rules.
- Row-vector indexing preserves a partial element-type bound rather than
  turning an unknown element type into an exact `AbstractMatrix{Any}`.
- Quantile allocation signatures account for probability types, including
  wider floating probabilities and integer probabilities. Other numerical
  types use allocation-only inference, without evaluating the quantile.

## 0.1.6

- `infer_call` describes the comparisons `<`, `<=`, `>`, `>=`, `==` and `!=`
  of two machine-real scalars: a `Bool` for every pair of types.
- `infer_call` describes `ifelse(c, x, y)` with a `Bool` condition and
  machine-real scalar branches. Branches of one type give that type. Branches
  of different types leave the result's type to the condition's value, so the
  result is `:unknown` with `scalar_info(Union{A,B})`: a scalar of one of the
  two types.
- Their broadcasts follow the broadcast rule: scalar-only broadcasts are
  scalars with axes `()`, and a `Bool` result over arrays is a `BitArray`.
  `ifelse.(mask, x, y)` over arrays with branches of different types is
  `:unknown` with the broadcast axes, the standard-array family and element
  type bound `typejoin(A, B)`, because Base widens such a result from its
  values (`ifelse.([true, false], 1, 2.0)` is a `Vector{Real}`,
  `ifelse.([true, true], 1, 2.0)` a `Vector{Int64}`).

## 0.1.5

- `hcat`/`vcat` keep the result's axes and container family for array parts
  of any element type; the element type is still promoted only over
  machine-real parts, otherwise the result is `:unknown` with element type
  `Any`.

## 0.1.4

- `cumsum`/`cumprod` keep their operand's axes: a vector with or without
  `dims`, and any standard array or row vector over a known integer `dims`.

## 0.1.3

- The remaining scalar functions and reductions of RKPPL's assignment
  functions: `log10`, `log1p`, `expm1`, `abs`, `tanh`, `minimum`, `maximum`,
  Statistics' `var`, and LogExpFunctions' `logaddexp` and `logistic` (a new
  weak-dependency extension).

## 0.1.2

- `SymbolicAxis` and the matrix, product, concatenation and reduction rules
  RKPPL's declaration shape inference needs, with the adjoint/transpose
  row-vector families.

## 0.1.1

- The metadata API: `ValueInfo`, `CallInfo` and `infer_call`.
