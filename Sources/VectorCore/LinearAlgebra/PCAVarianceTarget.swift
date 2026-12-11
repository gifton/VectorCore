extension PCAModel {
    /// Fits once at the required cap, then keeps the smallest prefix whose
    /// reported explained-variance ratios sum to at least the target.
    ///
    /// Ratios are accumulated in component order in Double, without tolerance
    /// or renormalization. The prefix preserves the cap fit's axes and statistics
    /// (PCAVarianceTargetTests.exactAndRandomizedPrefixesPreserveModelWords).
    /// A fresh fit at the returned count can use a different sketch.
    ///
    /// With an uncentered config, ratios describe energy about the origin.
    /// Computed Float variances are neither certified lower nor upper bounds
    /// on the variance captured by the returned directions. Randomized fitting
    /// adds approximation error. See PCAWhiteningTests.uncenteredWhiteningNormalizesEnergyNotCenteredVariance
    /// and poorSketchRetainsItsApproximationError.
    ///
    /// Identical centered rows miss every legal target with zero cumulative ratio
    /// and total variance, including when rounding leaves a positive fit statistic.
    /// PCAIdenticalRowsTests.roundedCenterCannotSupplyVariance and
    /// publicTargetAndFixedCountOnConstantAndNeighbor exercise this rule.
    ///
    /// - Complexity: One fixed-cap fit and O(maxComponents) prefix selection.
    ///   Checking for identical rows above 2^29 samples takes up to O(n * d)
    ///   comparisons and O(d) storage for the first row. Prefix axes occupy O(k * d).
    /// - Throws: .invalidData for a nonfinite target or one outside (0, 1],
    ///   before fit validation; otherwise existing fit errors. A missed target
    ///   throws .operationFailed with reason varianceTargetNotReached and
    ///   varianceTarget, cumulativeRatio, maxComponents and totalVariance metadata.
    public static func fit<V: VectorProtocol>(
        _ vectors: [V],
        varianceTarget: Float,
        maxComponents: Int,
        config: PCAConfig = PCAConfig()
    ) throws -> PCAModel where V.Scalar == Float {
        guard varianceTarget.isFinite, varianceTarget > 0, varianceTarget <= 1 else {
            throw ErrorBuilder(.invalidData)
                .message("PCA varianceTarget must be finite, greater than zero and at most one")
                .parameter("varianceTarget", value: String(varianceTarget))
                .build()
        }
        let model = try fit(vectors, components: maxComponents, config: config, countParameter: "maxComponents")
        // For n <= 2^29, each partial sum of an identical Float coordinate fits
        // in Double's 53 significand bits (24 + 29). Dividing by n recovers it exactly.
        let exactRepeatLimit = 1 << (Double.significandBitCount - Float.significandBitCount)
        guard config.center, vectors.count > exactRepeatLimit else {
            return try model.retainingVariance(varianceTarget)
        }
        return try model.retainingVariance(varianceTarget, checkingCenteredRows: vectors)
    }

    internal func retainingVariance<V: VectorProtocol>(
        _ target: Float, checkingCenteredRows rows: [V]
    ) throws -> PCAModel where V.Scalar == Float {
        if totalVariance > 0, let first = rows.first {
            let reference = first.withUnsafeBufferPointer { Array($0) }
            let identical = rows.dropFirst().allSatisfy { row in
                row.withUnsafeBufferPointer { reference.elementsEqual($0) }
            }
            if identical { throw varianceTargetMiss(target, reached: 0, total: 0) }
        }
        return try retainingVariance(target)
    }

    // PCAVarianceTargetTests.exactBoundaryAndNextFloat exercises the tolerance-free >=
    // boundary. accumulationRetainsTermsLostByFloat and cumulativeMissPreservesLeftToRightDoubleRounding
    // exercise the precision and order of the Double sum.
    internal func retainingVariance(_ target: Float) throws -> PCAModel {
        var reached: Double = 0
        for (index, ratio) in explainedVarianceRatio.enumerated() {
            reached += Double(ratio)
            if reached >= Double(target) {
                let count = index + 1
                return PCAModel(
                    mean: mean,
                    components: Array(components.prefix(count * inputDimension)),
                    explainedVariance: Array(explainedVariance.prefix(count)),
                    explainedVarianceRatio: Array(explainedVarianceRatio.prefix(count)),
                    inputDimension: inputDimension,
                    componentCount: count,
                    totalVariance: totalVariance)
            }
        }

        throw varianceTargetMiss(target, reached: reached, total: totalVariance)
    }

    private func varianceTargetMiss(_ target: Float, reached: Double, total: Double) -> VectorError {
        let zeroNote = total == 0 ? "; total variance is zero" : ""
        return ErrorBuilder(.operationFailed)
            .message("PCA variance target \(target) was not reached: \(reached) with maxComponents \(componentCount)\(zeroNote)")
            .parameter("reason", value: "varianceTargetNotReached")
            .parameter("varianceTarget", value: String(target))
            .parameter("cumulativeRatio", value: String(reached))
            .parameter("maxComponents", value: String(componentCount))
            .parameter("totalVariance", value: String(total))
            .build()
    }
}
