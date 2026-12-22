# UMAP starting positions

`Operations.umapPlacementStart` places new vectors relative to a caller-owned
reference map. It implements **rowLocalMembershipV1**, a stateless, membership
weighted starting-position approximation. Reference coordinates are a by-value
`[Float]` input. The result carries its own coordinate array.
There is no layout optimization, seed, fitted-model object or saved state.
Returning `UMAPResult` does not imply that refinement has run.

```swift
import VectorCore

let references = [DynamicVector([1, 0]), DynamicVector([0, 1])]
let queries = [DynamicVector([1, 0]), DynamicVector([0.8, 0.2])]
let start = try Operations.umapPlacementStart(
    queries, referenceVectors: references,
    referenceCoordinates: [-0.0, 7, 10, 10],
    dimensions: 2, config: .init(neighbors: 2, metric: .euclidean)
)
print(start.coordinates) // Flat, point-major: queries.count × dimensions.
```

A fitted map supplies its `coordinates` and `dimension`. Query and reference
vectors may have different concrete `VectorProtocol` types; both must have
`Scalar == Float` and the same positive vector dimension. The external
[`UMAPPlacementConsumer.swift`](../Scripts/ci/fixtures/compile-contracts/UMAPPlacementConsumer.swift)
exercises this public surface.

## Public types and ANN integration

`UMAPPlacementConfig(neighbors: 15, metric: .euclidean)` has two mutable fields:
positive `neighbors: Int` and `metric: KNNGraph.Metric`. The shared metric enum
is closed through 0.4.x with two cases, `.euclidean` and `.cosine`. No fit configuration is silently reused.

`BipartiteKNNGraph` has immutable, public `queryCount`, `referenceCount`,
`rowOffsets: [Int]`, `neighborIndices: [Int32]`, `distances: [Double]` and
`edgeCount`. Its throwing initializer takes the five stored properties.
`neighborRange(of:)` returns an entry range and preconditions a valid query index.
The query and reference index spaces are separate: diagonal entries are legal,
and equal counts do not switch the operation into fitting mode.

```swift
import VectorCore

let references = [DynamicVector([1, 0]), DynamicVector([0, 1])]
let queries = [DynamicVector([0.8, 0.2])]
let annDistances: [Float] = [0.3, 1.1]
let graph = try BipartiteKNNGraph(
    queryCount: 1, referenceCount: 2, rowOffsets: [0, 2],
    neighborIndices: [0, 1], distances: annDistances.map(Double.init)
)
let start = try Operations.umapPlacementStart(
    queries, referenceVectors: references, referenceCoordinates: [0, 0, 10, 10],
    graph: graph, config: .init(neighbors: 15, metric: .euclidean)
)
print(start.coordinates)
```

The caller owns supplied distances and their units. For every nonmatching query,
the supplied row is authoritative: no recomputation, sorting, trimming, padding,
pruning or symmetrization occurs. `config.neighbors` remains validated as positive
but does not change the supplied degree. The metric still controls vector-domain
validation; cosine rejects zero vectors on both routes. Widening Float ANN
distances does not recover precision already lost by their producer.

`BipartiteKNNGraph.bruteForce(_:referenceVectors:neighbors:metric:progress:)`
builds a graph independently. It visits every reference and selects
`min(neighbors, referenceCount)` entries by final stored distance, then reference
index. These distances and near-tie rankings need not equal the existing
Float/Gram `KNNGraph` builder's output.

The constructor validates all offsets before traversing rows:

- Query count is nonnegative; reference count is `1...Int32.max`.
- Offsets have `queryCount + 1` entries, start at zero, end at the common entry
  count, and are monotone and bounded. Element and byte counts are checked.
- Every query row is nonempty. Errors identify the empty query's zero-based index.
- Indices are valid and unique within each row. Distances are finite, nonnegative
  Double values, sorted numerically by distance and then index. Negative zero is
  allowed. Invalid order is rejected without repair.
- Duplicate reference vectors at different indices remain distinct neighbors.
- Zero queries have offsets `[0]` and empty entry arrays, with a nonempty reference.

See [`BipartiteKNNGraphTests`](../Tests/ComprehensiveTests/BipartiteKNNGraphTests.swift).

## Validation and the exact-match override

Cancellation is checked before validation. The order for placement is:

1. Positive neighbor count, nonempty references, positive input/output dimensions,
   and representable storage counts.
2. All vector shapes, then the reference-coordinate count.
3. Supplied graph query/reference counts.
4. All original reference elements, then query elements, then reference coordinates
   must be finite. Errors identify the offending side, row and component.
5. For cosine, every reference and query must be nonzero, including unused or
   exact-matching vectors. Euclidean accepts zero vectors.

For both `Operations.umapPlacementStart` and `BipartiteKNNGraph.bruteForce`,
keep [query and reference rows stable](Linear_Algebra_and_Projection.md#stable-vector-inputs)
until the call returns or throws, including during progress handlers.

All validation precedes callbacks and placement output. The current
[packing code](../Sources/VectorCore/ManifoldLearning/UMAPPlacementInput.swift)
borrows each row's buffer once, checks its length and copies its values.
Numerical loops do not repeatedly use the generic allocating subscript.
Allocation failure itself is not a recoverable error guarantee.
Invalid shapes/data/configuration use `VectorError`; numerical
range or convergence failures throw instead of synthesizing a fallback point.

After validation, equal original Float elements identify an exact match, with no
epsilon or normalization. Vector `+0` and `-0` compare equal. The lowest matching
reference index **over the entire reference set** wins, and its coordinate Float
words are copied, including signed zeros. This overrides even a supplied graph
that omits that reference or stores conflicting distances. Fingerprints only find
candidates; original values verify every candidate. Cosine scalar multiples,
computed distance zero and membership one are insufficient to trigger copying.

Zero queries validate the full reference/coordinate input, check cancellation,
return an empty result of the requested dimension and emit no events.

Tests: [`UMAPPlacementExactMatchTests`](../Tests/ComprehensiveTests/UMAPPlacementExactMatchTests.swift),
[`UMAPPlacementAuthorityTests`](../Tests/ComprehensiveTests/UMAPPlacementAuthorityTests.swift),
[`UMAPPlacementRangeTests`](../Tests/ComprehensiveTests/UMAPPlacementRangeTests.swift).

### One Float step can change the starting position

**Keep each training row's fitted coordinates by index.** Duplicate vectors
can have different map positions. Placing either duplicate again copies the
position at the lowest matching index, even if a supplied row lists only the
later duplicate. Changing the sign of a zero component preserves the match.
Moving a component one Float step can instead trigger interpolation, even at
zero cosine distance.

For example, take scalar references `1...15` with map coordinate 1 for the first
and 0 for the rest. With all 15 Euclidean neighbors, query `1` copies 1, while
`Float(1).nextUp` starts near 0.25. Only the nearest point has a nonzero
coordinate, so the result shows its share of the weight. The switch from copying
to averaging means you cannot rely on continuity at an exact match. How far
the start moves depends on the neighbors and their map positions.
See [`oneFloatStepSwitchesFromCopyToQuarterWeight`](../Tests/ComprehensiveTests/UMAPPlacementInterpolationTests.swift).

For a nonmatching query, count the **actual** neighbors `m` in its row. A built
row has `min(config.neighbors, referenceCount)` entries. A supplied row keeps
its own count. Placement uses the minimum stored distance, including zero.
[Training](../Sources/VectorCore/ManifoldLearning/FuzzySimplicialSet.swift)
uses the nearest positive distance when available. Each neighbor at the
placement minimum gets weight 1 before normalization, so its share is
`1 / sum(final weights)`.

- When [calibration](#arithmetic-contract) reaches `log2(m + 1)` within tolerance
  and the bandwidth floor leaves the solution unchanged, each minimum gets
  about a quarter at `m = 15` because `log2(16) = 4`.
- If the number of tied minima exceeds the target, the target is unreachable.
  If it equals the target, farther points get zero weight before the floor.
  When all distances tie, each neighbor gets `1 / m`.
- The floor is 0.001 times the row's mean distance. Raising the bandwidth can
  increase farther neighbors' weights and reduce each minimum's share, even
  when the solver reached the target.

## Arithmetic contract

Batch independence is scoped to one library binary, runtime/platform and normal
floating-point environment. An unchanged query/reference set and corresponding
supplied row produce the same words when the query is alone, moved or batched.
There is no cross-toolchain, cross-OS or cross-architecture bit identity promise.
The operation draws no numerical random numbers. Hash-table seeding cannot choose
the result: candidates are verified in ascending original reference order.

Every reduction below uses increasing component or stored-entry order and the
same compensated Double sum, initialized with zero sum and correction:

```text
y = term - correction
next = sum + y
correction = (next - sum) - y
sum = next
```

Euclidean widens original Float components, sums squared differences directly and
takes the Double square root. Cosine computes compensated Double squared norms,
normalizes into Double, reduces component products, checks finiteness, then stores
`min(2, max(0, 1 - dot))`. No Gram identity, Float normalization or batched BLAS is
used. Double storage permits distances greater than Float's maximum for valid
finite Float pairs.

Calibration uses the stored distance words, whether VectorCore computed them or
the caller supplied them. Rounding during cosine normalization can affect the
interpolation even for vectors pointing in the same direction. On the M3 Max
reference host with Xcode 27.2, references `(1,1)` and `(3,3)`, mapped to 0 and
10, gave these results with two neighbors. Both queries differ from both
reference vectors.

| Query | Binary64 distances in original reference order | Float starting position |
|---|---|---:|
| `(2,2)` | `[2^-52, 0]` | 6.30932188 |
| `(6,6)` | `[0, 0]` | 5 |

For the first row the second reference has unit membership and the first has
membership approximately `log2(3) - 1`. For the second row both memberships are
one. Replaying the computed graph on the supplied route gave the same Float
words. The earlier nearest-positive calibration gave 5 for both queries.

For a row of `m >= 1` distances, calibration is:

```text
rho = minimum distance in the row, including zero
delta[j] = max(0, d[j] - rho)
z = number of zero deltas
target = log2(Double(m) + 1)
tolerance = 1e-5 * max(1, target)
```

The row minimum includes an exact zero distance even when the original vectors differ.
The 30 November 2026 development observation used the nearest positive distance. The 10 December observation uses the row minimum. Every entry participates.
When all deltas are zero or `z >= target`, the pre-floor bandwidth is zero. Otherwise solve
`z + sum(exp(-delta[j] / sigma), positive deltas) = target` in log bandwidth.
With `u[j] = log(delta[j])`, `p = m-z` and
`epsilon = min(tolerance/4, (target-z)/2)`, the bracket is:

```text
low = min(u) - log(-log(epsilon / Double(p)))
high = max(u) + log(2)
S(ell) = z + orderedSum(exp(-exp(u[j] - ell)))
```

Evaluate `S(low)` and return `low` if its absolute residual is at most
`tolerance`. Otherwise evaluate `S(high)` and apply the same test. The upper
endpoint cannot be accepted on a solving row.
In real arithmetic, each positive delta contributes at least `exp(-1/2)` there.
Rounding `max(u) + log(2)` in binary64 can lower that contribution slightly.
For example, on an M3 Max with Xcode 27.2, the row
`[0, Double.greatestFiniteMagnitude]` gives `0.60653065971261677` for the
positive term.

Use `0.60` per positive term as a conservative bound. The log of any positive
finite binary64 delta lies between −745 and 710, so rounding the upper endpoint
moves it by at most `2^-44`. Even a `2^-43` increase in the inner exponent’s
argument leaves the smallest membership above `0.6065`. A row has at most
`Int32.max` terms of size at most one, so the rounding scale for each compensated
addition is below `1e-6`. With at least one zero delta contributing one,
`1 + 0.60 (m-1)` exceeds the acceptance threshold `(1+1e-5) log2(m+1)` by
more than 0.015 at `m = 2`. The bound grows by 0.60 per neighbour, while the
threshold’s slope is below 0.481 for every `m >= 2`.

Require a strict bracket. Evaluate `middle = low + (high - low) / 2` and accept
the first midpoint within tolerance. If `S(middle) > target`, set `high = middle`.
Otherwise set `low = middle`. Allow at most 64 bisections after the two endpoint
evaluations. Missing bracket or convergence throws with the query index. Nested
exponential overflow to infinity contributes weight zero; underflow to zero
contributes weight one. NaNs are failures.

The floor uses only this row. For `a = max(d) > 0`, compute
`scaledMean = orderedSum(d[j]/a)/Double(m)` and
`logFloor = log(a) + log(scaledMean) + log(1e-3)`; an all-zero row has zero floor.
The effective log bandwidth is the maximum of the solution and this log floor,
with zero represented by negative infinity. A physical sigma need not fit Double.
The floor can change the final weight sum away from the target.

Zero deltas receive weight one. Positive deltas with zero bandwidth receive zero;
otherwise weight is `exp(-exp(log(delta)-effectiveLogBandwidth))`. Every weight is
checked finite and within `[0,1]`. There is no threshold pruning.

For each output axis, sum weighted reference coordinates and weights separately
in stored order using the compensated recurrence. Divide, check finiteness, clamp
the final Double value to that row's coordinate minimum/maximum, then convert to
Float once. At least one delta is zero, hence the denominator is at least one.
Exact matches bypass all coordinate arithmetic. Ordinary interpolated zero signs
follow the arithmetic; only exact copies promise signed-zero preservation.

This variant is deliberately different from upstream transform: its target,
connectivity, floor, exact-match decision and empty-row policy differ. It is not
Python numerical parity. The mathematical fixtures, including the analytic
golden-ratio row at three scales, live in
[`UMAPPlacementCalibrationTests`](../Tests/ComprehensiveTests/UMAPPlacementCalibrationTests.swift).
[`UMAPPlacementBatchTests`](../Tests/ComprehensiveTests/UMAPPlacementBatchTests.swift)
compares coordinate words, neighbor indices and distance words across batch sizes
1, 2, 255, 256, 257 and 1,025. The 768-component fixture crosses both 256-row
boundaries with 257 references and 257 queries. The independent test implementation
also compares distance and coordinate words on 96-component inputs under both metrics.
See [the ordered-arithmetic tests](../Tests/ComprehensiveTests/UMAPPlacementArithmeticTests.swift).

## Progress, cancellation and cost

`UMAPPlacementProgress` is a separate `Sendable, Equatable` value. Its public
initializer stores `stage`, `completed` and `total` unchanged, allowing synthetic
values. Later releases may add placement stages. Include a `default` case when
switching over `UMAPPlacementProgress.Stage`. The library emits the following
sequence after validation:

| Stage | Units and completed counts | Routes |
|---|---|---|
| `.preparation` | One unit: 0, 1 | All nonempty calls |
| `.graph` | Query rows: 0, each 256-row boundary, final count | Built placement and standalone builder |
| `.placement` | Query rows: 0, each 256-row boundary, final count | Both placement routes |

A final multiple of 256 appears only once. Real events have positive totals.
Callbacks run synchronously on the calling thread and are not retained after the
call. The optional closure is escaping under Swift's type rules. Cancellation is
checked on entry, between preparation passes and blocks of at most 256 rows, and
before/after callbacks including completion. Checks run without a handler too.
Observed cancellation throws `CancellationError` with no partial result. A wide
row or work between checkpoints has no wall-clock interruption bound. Error or
cancellation can terminate an event sequence early.

[`UMAPPlacementProgressTests`](../Tests/ComprehensiveTests/UMAPPlacementProgressTests.swift)
and [`UMAPPlacementCancellationTests`](../Tests/ComprehensiveTests/UMAPPlacementCancellationTests.swift)
cover all three routes. The existing `UMAPProgress.Stage` remains at its four fit
cases through 0.4.x; this addition does not change fit arithmetic or graph behavior.

For R references, Q queries, input dimension D, output dimension L, E supplied
edges and built degree K, supplied placement has expected work
`O((R+Q)D + RL + EL)`, including at most 66 membership-sum evaluations per
nonmatching row (two bracket endpoints and up to 64 bisections).
Placement validates the references even for an empty query batch. A nonempty batch also builds the exact-match index. Fingerprint collisions can increase
lookup work. Building neighbors additionally costs `O(QR(D+K))` with the initial
sorted bounded top-k implementation. Storage is linear in packed inputs, graph
entries, reference coordinates and outputs; no dense Q×R distance matrix is used.

See [placement observations](UMAP_Placement_Observations.md) for measured costs,
descriptive quality comparisons and their limits. Future refinement has a
separate contract and may change both exact matches and batch behavior.
