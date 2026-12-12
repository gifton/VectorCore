import Foundation
import Testing
@testable import VectorCore

@Suite struct PCAVarianceTargetTests {
    @Test(arguments: [false, true])
    func analyticSpectrumSelectsSmallestPrefix(_ swift: Bool) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            let data = PCAExtensionFixtures.diagonal
            let full = try PCAModel.fit(data, components: 3)
            #expect(abs(Double(full.explainedVarianceRatio[0]) - 16.0 / 21) < 2e-6)
            for (target, count): (Float, Int) in [(0.7, 1), (0.9, 2), (0.99, 3)] {
                let selected = try PCAModel.fit(data, varianceTarget: target, maxComponents: 3)
                PCAExtensionFixtures.expectPrefix(selected, of: full, count: count)
            }
        }
    }

    @Test func exactBoundaryAndNextFloat() throws {
        let model = PCAExtensionFixtures.model(variances: [0.5, 0.25, 0.25])
        PCAExtensionFixtures.expectPrefix(try model.retainingVariance(0.75), of: model, count: 2)
        PCAExtensionFixtures.expectPrefix(try model.retainingVariance(Float(0.75).nextUp), of: model, count: 3)
        #expect(try model.retainingVariance(1).componentCount == 3)
        #expect(try model.retainingVariance(Float.leastNonzeroMagnitude).componentCount == 1)
    }

    @Test func accumulationRetainsTermsLostByFloat() throws {
        let tiny: Float = 0x1p-25
        let model = PCAExtensionFixtures.model(variances: [0.5, tiny, tiny])
        // Each small term is a tie rounding back to 0.5 in a Float accumulator.
        #expect((Float(0.5) + tiny + tiny).bitPattern == Float(0.5).bitPattern)
        #expect(try model.retainingVariance(Float(0.5).nextUp).componentCount == 3)
    }

    @Test func cumulativeMissPreservesLeftToRightDoubleRounding() throws {
        let tail: Float = 0x1p-54
        let model = PCAExtensionFixtures.model(variances: [0.5, tail, tail])
        let error = try PCAExtensionFixtures.error { _ = try model.retainingVariance(0.75) }
        #expect(error.context.additionalInfo["reason"] == "varianceTargetNotReached")
        let sum = try #require(Double(error.context.additionalInfo["cumulativeRatio"] ?? ""))
        #expect(sum.bitPattern == Double(0.5).bitPattern)
        #expect((0.5 + (Double(tail) + Double(tail))).bitPattern == Double(0.5).nextUp.bitPattern)
    }

    @Test func oneIsNotSpecialCasedOrRoundedUp() throws {
        let model = PCAExtensionFixtures.model(variances: [Float(1).nextDown])
        let error = try PCAExtensionFixtures.error { _ = try model.retainingVariance(1) }
        #expect(error.kind == .operationFailed)
        #expect(error.context.additionalInfo["reason"] == "varianceTargetNotReached")
        #expect(Double(error.context.additionalInfo["cumulativeRatio"] ?? "") == Double(Float(1).nextDown))
        #expect(error.context.additionalInfo["maxComponents"] == "1")
    }

    @Test(arguments: [false, true], [false, true])
    func exactAndRandomizedPrefixesPreserveModelWords(_ swift: Bool, _ centered: Bool) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            let data = PCAExtensionFixtures.sample()
            for oversampling in [2, Int.max] {
                let config = PCAConfig(oversampling: oversampling, powerIterations: 2, center: centered, seed: 17)
                let full = try PCAModel.fit(data, components: 5, config: config)
                let selected = try PCAModel.fit(data, varianceTarget: 0.25, maxComponents: 5, config: config)
                PCAExtensionFixtures.expectPrefix(selected, of: full, count: 1)
                let repeated = try PCAModel.fit(data, varianceTarget: 0.25, maxComponents: 5, config: config)
                PCAExtensionFixtures.expectPrefix(repeated, of: selected, count: 1)
            }
        }
    }

    @Test func fitsOnlyOnceAtTheRequestedCap() throws {
        let calls = PCAFactorizationCalls()
        let provider = PCARecordingProvider(base: Operations.linearAlgebraProvider, calls: calls)
        let selected = try Operations.$linearAlgebraProvider.withValue(provider) {
            try PCAModel.fit(PCAExtensionFixtures.sample(), varianceTarget: 0.5, maxComponents: 5,
                             config: PCAConfig(oversampling: 2, powerIterations: 2))
        }
        #expect(selected.componentCount == 1)
        #expect(calls.snapshot().svdRows == [7])
        #expect(calls.snapshot().qrCount == 5)
    }

    @Test(arguments: [false, true])
    func publicTargetOneReportsMeasuredSubunitSpectrum(_ swift: Bool) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            let rows = [Float(-1), 0, 1].map { DynamicVector([$0]) }
            let fit = try PCAModel.fit(rows, components: 1)
            let ratio = try #require(fit.explainedVarianceRatio.first)
            try #require(ratio > 0 && ratio < 1)
            let error = try PCAExtensionFixtures.error {
                _ = try PCAModel.fit(rows, varianceTarget: 1, maxComponents: 1)
            }
            #expect(error.kind == .operationFailed)
            #expect(error.context.additionalInfo["reason"] == "varianceTargetNotReached")
            #expect(error.context.additionalInfo["maxComponents"] == "1")
            let reached = try #require(Double(error.context.additionalInfo["cumulativeRatio"] ?? ""))
            #expect(reached.bitPattern == Double(ratio).bitPattern)
        }
    }

    @Test func capMissReportsTargetReachedAndTotal() throws {
        let error = try PCAExtensionFixtures.error {
            _ = try PCAModel.fit(PCAExtensionFixtures.diagonal, varianceTarget: 0.9, maxComponents: 1)
        }
        let info = error.context.additionalInfo
        #expect(error.kind == .operationFailed)
        #expect(info["reason"] == "varianceTargetNotReached")
        #expect(Float(info["varianceTarget"] ?? "") == Float(0.9))
        #expect(info["maxComponents"] == "1")
        let reached = try #require(Double(info["cumulativeRatio"] ?? ""))
        #expect(abs(reached - 16.0 / 21) < 2e-6)
        let total = try #require(Double(info["totalVariance"] ?? ""))
        #expect(abs(total - 24) < 1e-12)
        #expect(info["message"]?.contains("zero") == false)
    }

    @Test(arguments: [false, true])
    func zeroTotalReportsZeroAndFixedCountRemainsLegal(_ swift: Bool) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            let data = Array(repeating: DynamicVector([Float(7), 7, 7]), count: 4)
            let fixed = try PCAModel.fit(data, components: 2)
            #expect(fixed.explainedVarianceRatio.allSatisfy { $0.bitPattern == Float(0).bitPattern })
            let error = try PCAExtensionFixtures.error { _ = try PCAModel.fit(data, varianceTarget: 0.5, maxComponents: 2) }
            #expect(error.context.additionalInfo["reason"] == "varianceTargetNotReached")
            #expect(Double(error.context.additionalInfo["cumulativeRatio"] ?? "") == 0)
            #expect(Double(error.context.additionalInfo["totalVariance"] ?? "") == 0)
            #expect(error.context.additionalInfo["message"]?.contains("total variance is zero") == true)
        }
    }

    @Test(arguments: [false, true])
    func randomizedZeroSpectrumReportsMissAndValidatesQueries(_ swift: Bool) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            let vector = [Float](repeating: 7, count: 20)
            let data = Array(repeating: DynamicVector(vector), count: 40)
            let config = PCAConfig(oversampling: 2)
            let calls = PCAFactorizationCalls()
            let recorder = PCARecordingProvider(base: Operations.linearAlgebraProvider, calls: calls)
            let model = try Operations.$linearAlgebraProvider.withValue(recorder) {
                try PCAModel.fit(data, components: 3, config: config)
            }
            #expect(calls.snapshot().svdRows == [5])
            #expect(model.explainedVarianceRatio.map(\.bitPattern) == [0, 0, 0])
            let error = try PCAExtensionFixtures.error {
                _ = try Operations.$linearAlgebraProvider.withValue(recorder) {
                    try PCAModel.fit(data, varianceTarget: 0.5, maxComponents: 3, config: config)
                }
            }
            #expect(calls.snapshot().svdRows == [5, 5])
            #expect(calls.snapshot().qrCount == 10)
            let info = error.context.additionalInfo
            #expect(error.kind == .operationFailed && info["reason"] == "varianceTargetNotReached")
            #expect(Double(info["cumulativeRatio"] ?? "") == 0 && Double(info["totalVariance"] ?? "") == 0)
            #expect(info["message"]?.contains("total variance is zero") == true)
            let single = try model.transform(vector, whiten: true)
            let batch = try model.transform(data, whiten: true)
            #expect(single.map(\.bitPattern) == [0, 0, 0])
            #expect(batch.count == data.count)
            #expect(batch.allSatisfy { $0.map(\.bitPattern) == [0, 0, 0] })
            var invalid = vector
            invalid[17] = .infinity
            let singleError = try PCAExtensionFixtures.error { _ = try model.transform(invalid, whiten: true) }
            let batchError = try PCAExtensionFixtures.error { _ = try model.transform([DynamicVector(invalid)], whiten: true) }
            #expect(singleError.kind == .invalidData && batchError.kind == .invalidData)
            let short = Array(vector.dropLast())
            let shape = try PCAExtensionFixtures.error { _ = try model.transform(short, whiten: true) }
            let ragged = try PCAExtensionFixtures.error {
                _ = try model.transform([DynamicVector(invalid), DynamicVector(short)], whiten: true)
            }
            #expect(shape.kind == .dimensionMismatch && ragged.kind == .dimensionMismatch)
            #expect(try model.transform([DynamicVector](), whiten: true).isEmpty)
        }
    }

    @Test(arguments: [false, true])
    func underflowedPublishedVarianceStillHasPositiveRatio(_ swift: Bool) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            let data = [DynamicVector([Float(-1e-30)]), DynamicVector([Float(1e-30)])]
            let model = try PCAModel.fit(data, varianceTarget: 0.5, maxComponents: 1)
            #expect(model.explainedVariance[0].bitPattern == Float(0).bitPattern)
            #expect(model.explainedVarianceRatio[0] > 0.99)
            #expect(model.totalVariance > 0)
            let controlled = PCAExtensionFixtures.model(variances: [0], ratios: [0], total: 1e-60)
            let error = try PCAExtensionFixtures.error { _ = try controlled.retainingVariance(0.5) }
            #expect(error.context.additionalInfo["message"]?.contains("total variance is zero") == false)
            #expect(Double(error.context.additionalInfo["totalVariance"] ?? "") == 1e-60)
        }
    }

    @Test(arguments: [Float.zero, -Float.zero, -0.1, Float(1).nextUp, .infinity, -.infinity, .nan])
    func invalidTargetsPrecedeFitValidation(_ target: Float) throws {
        let error = try PCAExtensionFixtures.error {
            _ = try PCAModel.fit([DynamicVector](), varianceTarget: target, maxComponents: -1)
        }
        #expect(error.kind == .invalidData)
        #expect(error.context.additionalInfo["varianceTarget"] != nil)
    }

    @Test func publicTargetOfOneReachesCapValidation() throws {
        let error = try PCAExtensionFixtures.error {
            _ = try PCAModel.fit(PCAExtensionFixtures.diagonal, varianceTarget: 1, maxComponents: 0)
        }
        #expect(error.kind == .invalidDimension)
        #expect(error.context.additionalInfo["dimension"] == "0")
    }

    @Test(arguments: [0, -1, 5, Int.max])
    func invalidCapsAreNotClamped(_ cap: Int) throws {
        let error = try PCAExtensionFixtures.error {
            _ = try PCAModel.fit(PCAExtensionFixtures.diagonal, varianceTarget: 0.1, maxComponents: cap)
        }
        #expect(error.kind == .invalidDimension)
        #expect(error.context.additionalInfo["reason"]?.hasPrefix("maxComponents must be in 1...4") == true)
        let fixed = try PCAExtensionFixtures.error {
            _ = try PCAModel.fit(PCAExtensionFixtures.diagonal, components: cap)
        }
        #expect(fixed.context.additionalInfo["reason"]?.hasPrefix("components must be in 1...4") == true)
    }

    @Test func existingFitErrorsAndProviderIdentitySurvive() throws {
        let ragged = [DynamicVector([Float(1), 2]), DynamicVector([Float(3)])]
        let shape = try PCAExtensionFixtures.error { _ = try PCAModel.fit(ragged, varianceTarget: 0.5, maxComponents: 0) }
        #expect(shape.kind == .dimensionMismatch)
        let bad = [DynamicVector([Float.nan]), DynamicVector([Float(1)])]
        let finite = try PCAExtensionFixtures.error { _ = try PCAModel.fit(bad, varianceTarget: 0.5, maxComponents: 1) }
        #expect(finite.kind == .invalidData)
        let sentinel = PCAFitFailure()
        do {
            _ = try Operations.$linearAlgebraProvider.withValue(PCAThrowingProvider(error: sentinel)) {
                try PCAModel.fit(PCAExtensionFixtures.diagonal, varianceTarget: 0.9, maxComponents: 3)
            }
            Issue.record("Provider failure was swallowed")
        } catch {
            #expect((error as? PCAFitFailure) === sentinel)
        }
    }
}

private final class PCAFitFailure: Error, Sendable {}
private struct PCAThrowingProvider: LinearAlgebraProvider {
    let error: PCAFitFailure
    func qrThin(_ a: [Float], rows: Int, columns: Int) throws -> QRFactorization { throw error }
    func svdThin(_ a: [Float], rows: Int, columns: Int) throws -> SingularValueDecomposition { throw error }
    func symmetricEigen(_ a: [Float], dimension: Int, computeEigenvectors: Bool) throws -> SymmetricEigenDecomposition { throw error }
}
