# PCA variance targets and whitening

These additive APIs are unreleased item 3.6. Existing fixed-count fits and
transforms remain available. See [release status](../RELEASE_STATUS.md) for
qualification and [linear algebra](Linear_Algebra_and_Projection.md#pca) for
providers, structural bounds and the existing projection contract.

## Usage

Keep [vector inputs stable](Linear_Algebra_and_Projection.md#stable-vector-inputs)
until each call returns or throws, including during custom provider calls.
[Variance target selection](../Sources/VectorCore/LinearAlgebra/PCAVarianceTarget.swift)
uses the fitted ratios and, for the identical-row check, the packed fit
input. Both fixed-count and target-based
[`Operations.pca` overloads](../Sources/VectorCore/LinearAlgebra/PCAOptions.swift)
can read the rows again for projection, with or without whitening.

```swift
import VectorCore

let rows: [[Float]] = [[1, 0], [-1, 0], [0, 2], [0, -2]]
let sample = rows.map { DynamicVector($0) }
// Fit once at a cap of two, then retain the first prefix reaching 75%.
let model = try PCAModel.fit(sample, varianceTarget: 0.75, maxComponents: 2)
precondition(model.componentCount == 1)
let raw = try model.transform(sample)
let white = try model.transform(sample, whiten: true)
let newPoint = try model.transform([Float](arrayLiteral: 0, 4), whiten: true)
precondition(raw.count == 4 && white.count == 4 && newPoint.count == 1)
let fixed = try Operations.pca(sample, components: 2, whiten: true)
let selected = try Operations.pca(sample, varianceTarget: 0.75,
                                  maxComponents: 2, whiten: true)
precondition(fixed.model.componentCount == 2 && selected.model.componentCount == 1)
```

`config: PCAConfig` is available on every fit and one-shot form and defaults to
`PCAConfig()`. Both single-vector and batch `transform(_:whiten:)` require an
explicit Boolean. The fixed-count `Operations.pca` whitening overload also
requires it; the target-based overload defaults to `false`. Whitening is a
transform option, not model state. Apply it explicitly to future points. The
returned model retains its original axes, mean and statistics.

## Selecting a prefix

`varianceTarget` must be a finite Float in `(0, 1]`. Validation precedes fitting.
`maxComponents` is mandatory and uses the existing bounds: for `n >= 2` rows of
dimension `d > 0`, `1...min(n - 1, d)` when centered, or `1...min(n, d)` when
uncentered. Invalid caps are rejected without clamping.

One fixed-count fit runs at the cap. A successful centered fit on identical
rows reports the zero-variance miss described below. For other inputs, selection
adds the reported Float `explainedVarianceRatio` entries, in component order, to a Double sum and retains
the smallest prefix whose sum is `>= Double(varianceTarget)`. There is no tolerance,
renormalization, adaptive cap increase or second factorization. Target `1` uses
the same comparison and can fail because of truncation, approximation or rounding.
A fresh fit at the returned count may use a different sketch and need not reproduce
the retained prefix. Ratios still use the full panel's total energy, not just the
retained energy. Prefix arrays preserve their original words and mean.

Published Float variances may underflow to zero while ratios and the internal
Double total remain positive. Small published variances also limit whitening accuracy,
as described under Whitening arithmetic. See `exactAndRandomizedPrefixesPreserveModelWords`,
`accumulationRetainsTermsLostByFloat`, `cumulativeMissPreservesLeftToRightDoubleRounding`,
`oneIsNotSpecialCasedOrRoundedUp` and
`underflowedPublishedVarianceStillHasPositiveRatio` in
[PCAVarianceTargetTests](../Tests/ComprehensiveTests/PCAVarianceTargetTests.swift).

An invalid target throws `.invalidData` with `varianceTarget` metadata. A missed
target throws `VectorError` of kind `.operationFailed` with the following
`context.additionalInfo` entries:

| Key | Meaning |
|---|---|
| `reason` | `varianceTargetNotReached` |
| `varianceTarget` | Requested Float target, round-trip decimal string |
| `cumulativeRatio` | Ordered Double sum at the cap, or zero for identical centered rows |
| `maxComponents` | Fitted cap |
| `totalVariance` | Full-panel Double statistic, or zero for identical centered rows |

After the capped fit succeeds, both target entry points report a miss with
`cumulativeRatio=0.0` and
`totalVariance=0.0` when every finite input row has the same coordinates and
`config.center` is true. Coordinate equality treats `+0` and `-0` as equal.
Every legal positive target misses, including the smallest positive Float and
`1`. The same zero-variance diagnostic applies when the fitted total is zero.
Errors from the capped fit propagate first, including input or configuration
errors, provider failures and an unrepresentable published Float variance.

Fixed-count fitting remains available on identical rows. For example, with
536,870,945 copies of `16,777,215`, the rounded fixed-count mean is
`16777215.000000002` and the reported ratio is `1.0000001192092896`.
The centered target fit reports zero reached on those same rows. A difference
in any column uses ordinary prefix selection. With `center: false`, even a
constant nonzero input can reach a target through its energy about the origin.
[PCA identical-row tests](../Tests/ComprehensiveTests/PCAIdenticalRowsTests.swift)
and the [public fit results](reviews/2026-12-10-pca-options/controls.json) cover these cases.

## Whitening arithmetic

For reported variance `lambda[j]` and existing Float projection `y[j]`, active
coordinates become `Float(Double(y[j]) / sqrt(Double(lambda[j])))`. The cutoff is
`Double(max(lambda)) * Double(Float.ulpOfOne)`, where `Float.ulpOfOne = 2^-23`.
At or below it, output is literal positive Float zero. The comparison and square
roots use Double, including for subnormal variances, with one square root per
active component per call. This relative cutoff is an engineering choice for
suppressing poorly resolved axes.

A sufficient bound for all active denominators to come from normal Float variances is
`max(lambda) >= Float.leastNormalMagnitude / Float.ulpOfOne = 2^-103`
(about `9.86e-32`), up to `Float.greatestFiniteMagnitude`, subject to the
existing fit and projection range checks. At the lower bound the relative cutoff equals the smallest normal
Float, `2^-126`, and retention requires a variance strictly above the cutoff.
Rounding in a refit can still move an axis across the cutoff, even when the scaled
inputs are exactly representable and the reported variances in both fits are normal.
Below the bound, a retained variance may round to a subnormal Float and give
inaccurate scaling without an error. The condition applies to the published
variances of each fit. `whiteningJustInsideNormalVarianceRange` pins the cutoff
one Float step inside the bound and `fitJustAboveNormalVarianceBoundary` checks
the 96×20 training sample at 1.01 times the bound on both providers.
`fittedSmallestActiveAxisNearNormalBoundary` also fits two orthogonal axes with
the smaller variance just above the cutoff and checks its whitened sample variance.

The existing corresponding transform runs first, preserving validation, centering,
projection and failures. Invalid input still throws when every axis will become
zero; an empty batch returns empty output. Successful results are finite. Active
coordinates for which the Double quotient or its rounded Float is nonfinite throw
`.operationFailed` with `reason=whiteningResultNotRepresentable`, `row` and
`component` metadata. A Double quotient just above `Float.greatestFiniteMagnitude`
can round back to that finite Float and succeed. `roundedFloatDeterminesWhiteningOverflow`
exercises both sides of this rounding boundary. Single-vector failures use row `0`. Existing projection
overflow still throws even if a different fused arithmetic could normalize it
without overflow. No partial result is returned. Training mean and scales are
reused without estimating new-batch statistics. `whiten: false` delegates to the
existing transform.

See [PCAWhiteningTests](../Tests/ComprehensiveTests/PCAWhiteningTests.swift) and
[PCAWhiteningRangeTests](../Tests/ComprehensiveTests/PCAWhiteningRangeTests.swift):
`relativeCutoffIncludesEquality`, `newVectorsUseFitMeanAndScale`,
`subnormalCutoffMustBeMultipliedInDouble`, `zeroSpectrumStillValidatesBothInputs`,
`activeOverflowIdentifiesItsRowAndComponent`, `projectionFailuresRemainProjectionFailures`
and `falsePreservesLegacyWordsAndModelIsImmutable`.

## Numerical interpretation

Reported variances use `sigma[j]^2 / (n - 1)`. With `center: false`, this normalizes
energy about the origin; it is neither centered sample variance nor the conventional
raw second moment with denominator `n`.
`uncenteredWhiteningNormalizesEnergyNotCenteredVariance` tests the distinction.

For an ideal orthonormal randomized basis `Q`, compressed matrix `B = Qᵀ A` and
residual `E = (I - QQᵀ) A`, a right singular direction `v` of `B` satisfies
`||A v||² = sigma(B)² + ||E v||²`. Ideal compressed variance is therefore a lower
bound on that direction's full-panel energy. **Computed Float variances are
neither certified lower nor upper bounds**: centering, factorization and reporting
round. The internal total is accumulated in Double from the actual Float panel,
not from an exact real-valued dataset.

Randomized whitening need not give exactly unit training variance or identity
covariance. A poorly captured direction can have whitened energy above one.
`poorSketchRetainsItsApproximationError` checks independently measured projected
energy; whitening does not repair the subspace. The exact fixture's sample-variance
error budget is `5e-4`. On the resolved 96×20 sketch, each whitened axis has
sample variance within `5e-6` of one and within `1e-6` of its independently
projected variance divided by its reported variance
(`resolvedRandomizedFitHasUnitVarianceWithinApproximationBudget`). Scaling fixtures by `1e-4` and `1e4` agrees within
`5e-4 * max(1, abs(a), abs(b))` for corresponding whitened values
(`positiveScalingPreservesRepresentableWhitenedValues`). These are fixture budgets,
not universal guarantees. Input rounding, centering loss, variance underflow
and repeated eigenspaces can also change the result. No new
single-versus-batch or cross-platform bit equality is promised.

The derivation follows [Halko, Martinsson and Tropp, section 5.1](https://arxiv.org/html/0909.4061v2#S5.SS1).
[Scikit-learn PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
is a reference for the purpose of whitening, not an API or bit-parity contract.
[LAPACK SGELSS](https://netlib.org/lapack/explore-html/d2/d8d/sgelss_8f_source.html)
and [NumPy matrix rank](https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html)
illustrate relative singular-value thresholds; this API instead compares reported
variances with its explicitly specified cutoff.

## Cost and compatibility

After one fixed-cap fit, ordinary prefix selection scans up to `cap` ratios
and stores `O(k*d)` axis words for the returned prefix. For centered fits with
more than 2²⁹ rows, the target fit also checks coordinate equality in the same
column-major input used by the factorization. This stops at the first difference
and costs at most `O(n*d)` comparisons and `O(1)` extra storage. Through 2²⁹
rows, repeated Float coordinates sum exactly in Double during centering.
Whitening adds `O(k)` scales and `O(n*k)` postprocessing after the existing batch
projection; it neither refits nor projects twice. Fit a representative sample once
and transform the corpus in caller-sized batches. The immutable model does not
change the active provider's concurrency obligations.

[PCAOptionsTests](../Tests/ComprehensiveTests/PCAOptionsTests.swift) checks old typed
function references, one-fit composition and repeated same-seed words. The
ordinary-import [PCAOptionsConsumer](../Scripts/ci/fixtures/compile-contracts/PCAOptionsConsumer.swift)
executes the public forms, compares the returned models and measures whitened
sample variance on all ten axes of a 64×1,024 fit. The alpha function-reference
fixture contains 1,586 expressions compiled against the tag. Both CI compiler
families also compile 1,578 of them against the accepted snapshot and candidate.
The remaining eight cover the four namespace functions removed in CB-46.
References to members such as `TriangularMatrix.at` use the declaration's
generic constraints. The
[observation record](PCA_Options_Observations.md) describes costs on one host;
it does not establish a supported corpus-size envelope.
