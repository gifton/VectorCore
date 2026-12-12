extension PCAModel {
    /// Projects using the existing batch transform, optionally dividing each
    /// component by the fitted standard deviation.
    ///
    /// A component whose reported variance is at most 2^-23 times the largest
    /// reported variance becomes positive zero. The relative comparison and
    /// square roots use Double (PCAWhiteningTests.relativeCutoffIncludesEquality,
    /// PCAWhiteningRangeTests.subnormalCutoffMustBeMultipliedInDouble).
    /// Every retained variance is normal when the largest reported variance is at least
    /// 2^-103. Below this range a retained subnormal variance can give inaccurate scaling
    /// without an error. A refit can move a rounded variance across the cutoff even within the normal range.
    /// PCAWhiteningRangeTests.fittedSmallestActiveAxisNearNormalBoundary
    /// exercises the smallest retained axis. whiteningJustInsideNormalVarianceRange checks the cutoff tie.
    /// New vectors use the fit's statistics (PCAWhiteningTests.newVectorsUseFitMeanAndScale).
    ///
    /// Exact and randomized unit-variance budgets are measured by PCAWhiteningTests.exactFitHasUnitSampleVariance
    /// and resolvedRandomizedFitHasUnitVarianceWithinApproximationBudget.
    /// False preserves the legacy projection words
    /// (PCAWhiteningTests.falsePreservesLegacyWordsAndModelIsImmutable).
    ///
    /// - Complexity: Existing projection plus O(n * k) scaling, with O(k)
    ///   scale storage. No second projection pass.
    /// - Throws: Existing transform errors propagate (PCAWhiteningRangeTests.projectionFailuresRemainProjectionFailures).
    ///   A nonfinite Double quotient or nonfinite rounded Float throws .operationFailed with reason
    ///   whiteningResultNotRepresentable and row/component metadata (activeOverflowIdentifiesItsRowAndComponent).
    ///   A quotient just above the largest Float can round back to that finite value (roundedFloatDeterminesWhiteningOverflow).
    public func transform<V: VectorProtocol>(
        _ vectors: [V],
        whiten: Bool
    ) throws -> [[Float]] where V.Scalar == Float {
        var output = try transform(vectors)
        guard whiten, !output.isEmpty else { return output }
        let scales = whiteningScales()
        for row in output.indices {
            for component in 0..<componentCount {
                output[row][component] = try Self.whitenCoordinate(
                    output[row][component], scale: scales[component],
                    row: row, component: component)
            }
        }
        return output
    }

    /// Projects a single raw vector and optionally applies the same fitted
    /// scales and cutoff as the batch whitening overload.
    ///
    /// Existing single-vector validation and projection errors occur before
    /// scaling, even if every component is degenerate. A nonfinite Double quotient or nonfinite
    /// rounded Float reports row zero and the component in VectorError metadata.
    /// PCAWhiteningRangeTests.zeroSpectrumStillValidatesBothInputs and
    /// activeOverflowIdentifiesItsRowAndComponent exercise these diagnostics.
    /// roundedFloatDeterminesWhiteningOverflow exercises values on both sides of the conversion boundary.
    /// Preserve inferred legacy references; covered by
    /// PCAOptionsTests.oldFunctionReferencesAndDefaultWhiteningPreserveWords.
    @_disfavoredOverload
    public func transform(_ vector: [Float], whiten: Bool) throws -> [Float] {
        var output = try transform(vector)
        guard whiten else { return output }
        let scales = whiteningScales()
        for component in 0..<componentCount {
            output[component] = try Self.whitenCoordinate(
                output[component], scale: scales[component], row: 0, component: component)
        }
        return output
    }

    private func whiteningScales() -> [Double] {
        let largest = Double(explainedVariance.max() ?? 0)
        let cutoff = largest * Double(Float.ulpOfOne)
        return explainedVariance.map { variance in
            let value = Double(variance)
            return value <= cutoff ? 0 : value.squareRoot()
        }
    }

    private static func whitenCoordinate(
        _ value: Float, scale: Double, row: Int, component: Int
    ) throws -> Float {
        if scale.isZero { return 0 }
        let scaled = Double(value) / scale
        let result = Float(scaled)
        guard scaled.isFinite, result.isFinite else {
            throw ErrorBuilder(.operationFailed)
                .message("PCA whitening produced a nonfinite or unrepresentable Float at row \(row), component \(component)")
                .parameter("reason", value: "whiteningResultNotRepresentable")
                .parameter("row", value: String(row))
                .parameter("component", value: String(component))
                .build()
        }
        return result
    }
}
