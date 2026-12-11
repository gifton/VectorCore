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
    /// After a successful capped fit, identical centered rows miss every legal target
    /// with zero cumulative ratio and total variance, including after centering roundoff.
    /// PCAIdenticalRowsTests.roundedCenterCannotSupplyVariance and
    /// publicTargetAndFixedCountOnConstantAndNeighbor exercise this rule.
    /// providerMutationUsesCapturedPanel checks that selection uses the fit's captured coordinates.
    ///
    /// - Complexity: One fixed-cap fit and O(maxComponents) prefix selection.
    ///   Checking for identical rows above 2^29 samples takes up to O(n * d)
    ///   comparisons on the captured panel and O(1) additional storage. Prefix axes occupy O(k * d).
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
        let selection = PCAVarianceSelection(target: varianceTarget, centered: config.center, sampleCount: vectors.count)
        return try fit(vectors, components: maxComponents, config: config, countParameter: "maxComponents",
                       selection: selection)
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

    fileprivate func varianceTargetMiss(_ target: Float, reached: Double, total: Double) -> VectorError {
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

internal struct PCAVarianceSelection {
    private let target: Float
    private let checkIdenticalRows: Bool

    init(target: Float, centered: Bool, sampleCount: Int) {
        self.target = target
        // For n <= 2^29, each partial sum of an identical Float coordinate fits
        // in Double's 53 significand bits (24 + 29). Dividing by n recovers it exactly.
        let exactRepeatLimit = 1 << (Double.significandBitCount - Float.significandBitCount)
        checkIdenticalRows = centered && sampleCount > exactRepeatLimit
    }

    func select(from columnMajor: [Float], rows: Int, fitting fit: () throws -> PCAModel) throws -> PCAModel {
        let identical = checkIdenticalRows && columnsAreConstant(columnMajor, rows: rows)
        let model = try fit()
        if identical { throw model.varianceTargetMiss(target, reached: 0, total: 0) }
        return try model.retainingVariance(target)
    }

    private func columnsAreConstant(_ panel: [Float], rows: Int) -> Bool {
        for start in stride(from: 0, to: panel.count, by: rows) {
            let first = panel[start]
            for index in (start + 1)..<(start + rows) where panel[index] != first {
                return false
            }
        }
        return true
    }
}
