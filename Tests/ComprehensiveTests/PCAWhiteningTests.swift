import Foundation
import Testing
@testable import VectorCore

enum PCAWhiteningOracle {
    static func variance(_ rows: [[Float]], component: Int) -> Double {
        let mean = rows.reduce(0.0) { $0 + Double($1[component]) } / Double(rows.count)
        return rows.reduce(0.0) { sum, row in
            let residual = Double(row[component]) - mean
            return sum + residual * residual
        } / Double(rows.count - 1)
    }

    static func projectedVariance(_ vectors: [DynamicVector], model: PCAModel, component: Int) -> Double {
        let values: [[Float]] = vectors.map { vector in
            var projected: Double = 0
            for j in 0..<model.inputDimension {
                projected += Double(model.components[component * model.inputDimension + j])
                    * (Double(vector[j]) - model.mean[j])
            }
            return [Float(projected)]
        }
        return variance(values, component: 0)
    }
}

@Suite struct PCAWhiteningTests {
    @Test(arguments: [false, true])
    func exactFitHasUnitSampleVariance(_ swift: Bool) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            let data = PCAExtensionFixtures.diagonal
            let model = try PCAModel.fit(data, components: 4)
            let output = try model.transform(data, whiten: true)
            let magnitude = (7.0 / 8).squareRoot()
            for r in 0..<3 {
                #expect(abs(PCAWhiteningOracle.variance(output, component: r) - 1) <= 5e-4)
                for row in output { #expect(abs(abs(Double(row[r])) - magnitude) < 2e-5) }
            }
            for row in output { #expect(row[3].bitPattern == Float(0).bitPattern) }
        }
    }

    @Test(arguments: [false, true])
    func resolvedRandomizedFitHasUnitVarianceWithinApproximationBudget(_ swift: Bool) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            let data = PCAExtensionFixtures.sample()
            let calls = PCAFactorizationCalls()
            let provider = PCARecordingProvider(base: Operations.linearAlgebraProvider, calls: calls)
            let model = try Operations.$linearAlgebraProvider.withValue(provider) {
                try PCAModel.fit(data, components: 4, config: PCAConfig(oversampling: 4, powerIterations: 2, seed: 17))
            }
            #expect(calls.snapshot().svdRows == [8])
            #expect(calls.snapshot().qrCount == 5)
            let output = try model.transform(data, whiten: true)
            for r in 0..<4 {
                let observed = PCAWhiteningOracle.variance(output, component: r)
                let reference = PCAWhiteningOracle.projectedVariance(data, model: model, component: r)
                    / Double(model.explainedVariance[r])
                #expect(abs(observed - reference) <= 1e-6)
                #expect(abs(observed - 1) <= 5e-6)
            }
        }
    }

    @Test(arguments: [false, true])
    func poorSketchRetainsItsApproximationError(_ swift: Bool) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            let data = (0..<8).map { i in
                DynamicVector([i & 1 == 0 ? Float(4) : -4,
                               i & 2 == 0 ? Float(3) : -3,
                               i & 4 == 0 ? Float(2) : -2])
            }
            let model = try PCAModel.fit(data, components: 1, config: PCAConfig(oversampling: 0, powerIterations: 0, seed: 7))
            let output = try model.transform(data, whiten: true)
            let observed = PCAWhiteningOracle.variance(output, component: 0)
            let expected = PCAWhiteningOracle.projectedVariance(data, model: model, component: 0)
                / Double(model.explainedVariance[0])
            try #require(observed.isFinite && expected.isFinite)
            #expect(abs(observed - expected) <= 5e-5 * max(1, expected))
            #expect(observed > 1.01)
        }
    }

    @Test(arguments: [false, true])
    func exactlyRankDeficientAxesBecomePositiveZero(_ swift: Bool) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            let data = [[Float(-3), -6, 0], [-1, -2, 0], [1, 2, 0], [3, 6, 0]].map(DynamicVector.init)
            let model = try PCAModel.fit(data, components: 3)
            let output = try model.transform(data, whiten: true)
            #expect(abs(PCAWhiteningOracle.variance(output, component: 0) - 1) <= 5e-4)
            for row in output {
                #expect(row[1].bitPattern == Float(0).bitPattern)
                #expect(row[2].bitPattern == Float(0).bitPattern)
            }
        }
    }

    @Test(arguments: [false, true])
    func randomizedRankOneWhitening(_ swift: Bool) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            let rows = (0..<40).map { i in
                DynamicVector((0..<20).map { j in Float((i - 19) * (j + 1)) })
            }
            let calls = PCAFactorizationCalls()
            let recorder = PCARecordingProvider(base: Operations.linearAlgebraProvider, calls: calls)
            let model = try Operations.$linearAlgebraProvider.withValue(recorder) {
                try PCAModel.fit(rows, components: 3, config: PCAConfig(oversampling: 2))
            }
            #expect(calls.snapshot().svdRows == [5])
            let output = try model.transform(rows, whiten: true)
            #expect(abs(PCAWhiteningOracle.variance(output, component: 0) - 1) < 5e-4)
            for row in output {
                #expect(row[1].bitPattern == 0 && row[2].bitPattern == 0)
            }
        }
    }

    @Test func relativeCutoffIncludesEquality() throws {
        let epsilon = Float.ulpOfOne
        let model = PCAExtensionFixtures.model(variances: [1, epsilon.nextUp, epsilon, epsilon.nextDown, 0])
        let input: [Float] = [1, -0.01, -3, 4, -5]
        for output in [try model.transform(input, whiten: true),
                       try model.transform([DynamicVector(input)], whiten: true)[0]] {
            #expect(output[0].bitPattern == Float(1).bitPattern)
            let expected = Double(input[1]) / Double(epsilon.nextUp).squareRoot()
            #expect(abs(Double(output[1]) - expected) < 2e-6)
            for r in 2..<5 { #expect(output[r].bitPattern == Float(0).bitPattern) }
        }
        let scaled = PCAExtensionFixtures.model(variances: [4, 2 * epsilon])
        let output = try scaled.transform([Float(2), 1], whiten: true)
        #expect(output.map(\.bitPattern) == [Float(1), 0].map(\.bitPattern))
    }

    @Test func signedWhiteningUsesWidenedSquareRootsOnEveryAxis() throws {
        let variances: [Float] = [1, 4, 2]
        let model = PCAExtensionFixtures.model(variances: variances)
        let queries: [[Float]] = [[1, -5, 3], [-1, 5, -3]]
        let inputs = queries.map { DynamicVector($0) }
        let rawBatch = try model.transform(inputs)
        let scaledBatch = try model.transform(inputs, whiten: true)
        try #require(scaledBatch.count == inputs.count && rawBatch.count == inputs.count)
        func expectedWords(_ raw: [Float]) -> [UInt32] {
            zip(raw, variances).map { Float(Double($0.0) / Double($0.1).squareRoot()).bitPattern }
        }
        for (i, query) in queries.enumerated() {
            let raw = try model.transform(query)
            #expect(raw.map(\.bitPattern) == query.map(\.bitPattern))
            #expect(rawBatch[i].map(\.bitPattern) == query.map(\.bitPattern))
            let single = try model.transform(query, whiten: true)
            #expect(single.map(\.bitPattern) == expectedWords(raw))
            #expect(scaledBatch[i].map(\.bitPattern) == expectedWords(rawBatch[i]))
        }
        let roundedRoot = Double(Float(2).squareRoot())
        #expect(Float(3 / Double(2).squareRoot()).bitPattern != Float(3 / roundedRoot).bitPattern)
    }

    @Test func newVectorsUseFitMeanAndScale() throws {
        let model = try PCAModel.fit([DynamicVector([Float(8)]), DynamicVector([Float(12)])], components: 1)
        let queries = [DynamicVector([Float(14)]), DynamicVector([Float(22)])]
        let batch = try model.transform(queries, whiten: true)
        for (i, expected) in [Double(2).squareRoot(), 3 * Double(2).squareRoot()].enumerated() {
            #expect(abs(Double(batch[i][0]) - expected) < 2e-6)
            let single = try model.transform(queries[i].toArray(), whiten: true)
            #expect(abs(Double(single[0]) - expected) < 2e-6)
        }
    }

    @Test(arguments: [false, true])
    func uncenteredWhiteningNormalizesEnergyNotCenteredVariance(_ swift: Bool) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            let data = [DynamicVector([Float(1)]), DynamicVector([Float(3)])]
            let model = try PCAModel.fit(data, components: 1, config: PCAConfig(center: false))
            let output = try model.transform(data, whiten: true)
            #expect(abs(Double(output[0][0]) - 1 / Double(10).squareRoot()) < 1e-6)
            #expect(abs(Double(output[1][0]) - 3 / Double(10).squareRoot()) < 1e-6)
            let energy = output.reduce(0.0) { $0 + Double($1[0]) * Double($1[0]) }
            #expect(abs(energy - 1) < 2e-6)
            #expect(abs(PCAWhiteningOracle.variance(output, component: 0) - 0.2) < 2e-6)
        }
    }

    @Test func falsePreservesLegacyWordsAndModelIsImmutable() throws {
        let data = PCAExtensionFixtures.sample()
        let config = PCAConfig(oversampling: 2, seed: 71)
        let model = try PCAModel.fit(data, components: 3, config: config)
        let originalInputs = data.map { $0.toArray().map(\.bitPattern) }
        let raw = try model.transform(data)
        let explicit = try model.transform(data, whiten: false)
        #expect(raw.map { $0.map(\.bitPattern) } == explicit.map { $0.map(\.bitPattern) })
        for index in [0, data.count - 1] {
            #expect(try model.transform(data[index].toArray()).map(\.bitPattern)
                    == model.transform(data[index].toArray(), whiten: false).map(\.bitPattern))
        }
        let first = try model.transform(data, whiten: true)
        let repeated = try model.transform(data, whiten: true)
        #expect(first.map { $0.map(\.bitPattern) } == repeated.map { $0.map(\.bitPattern) })
        #expect(data.map { $0.toArray().map(\.bitPattern) } == originalInputs)
        let oneShot = try Operations.pca(data, components: 3, config: config, whiten: true)
        PCAExtensionFixtures.expectPrefix(oneShot.model, of: model, count: 3)
    }
}
