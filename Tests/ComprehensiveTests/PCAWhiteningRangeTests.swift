import Foundation
import Testing
@testable import VectorCore

@Suite struct PCAWhiteningRangeTests {
    @Test(arguments: [false, true], [Float(1e-4), Float(1e4)])
    func positiveScalingPreservesRepresentableWhitenedValues(_ swift: Bool, _ scale: Float) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            let data = PCAExtensionFixtures.sample()
            for oversampling in [2, Int.max] {
                let config = PCAConfig(oversampling: oversampling, seed: 31)
                let original = try PCAModel.fit(data, components: 3, config: config).transform(data, whiten: true)
                let scaled = data.map { DynamicVector($0.toArray().map { $0 * scale }) }
                let result = try PCAModel.fit(scaled, components: 3, config: config).transform(scaled, whiten: true)
                for i in data.indices {
                    for r in 0..<3 {
                        let a = Double(original[i][r]), b = Double(result[i][r])
                        #expect(a.isFinite && b.isFinite && abs(a - b) <= 5e-4 * max(1, abs(a), abs(b)))
                    }
                }
            }
        }
    }

    @Test func whiteningJustInsideNormalVarianceRange() throws {
        let boundary = Float.leastNormalMagnitude / Float.ulpOfOne
        let largest = boundary.nextUp
        let atCutoff = Float.leastNormalMagnitude.nextUp
        let retained = atCutoff.nextUp
        #expect((Double(largest) * Double(Float.ulpOfOne)).bitPattern == Double(atCutoff).bitPattern)
        let model = PCAExtensionFixtures.model(variances: [largest, retained, atCutoff])
        let query = [largest.squareRoot(), retained.squareRoot(), atCutoff.squareRoot()]
        let single = try model.transform(query, whiten: true)
        let batch = try model.transform([DynamicVector(query)], whiten: true)
        for row in [single, batch[0]] {
            #expect(abs(row[0] - 1) < 2e-6 && abs(row[1] - 1) < 2e-6)
            #expect(row[2].bitPattern == Float.zero.bitPattern)
        }
    }

    @Test(arguments: [false, true])
    func fitJustAboveNormalVarianceBoundary(_ swift: Bool) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            let data = PCAExtensionFixtures.sample()
            let config = PCAConfig(oversampling: 4, powerIterations: 2, seed: 17)
            let reference = try PCAModel.fit(data, components: 4, config: config)
            let boundary = Double(Float.leastNormalMagnitude) / Double(Float.ulpOfOne)
            let scale = Float((1.01 * boundary / Double(reference.explainedVariance[0])).squareRoot())
            let scaled = data.map { DynamicVector($0.toArray().map { $0 * scale }) }
            let fit = try PCAModel.fit(scaled, components: 4, config: config)
            let largest = Double(fit.explainedVariance[0])
            #expect(largest >= boundary && largest < 1.02 * boundary)
            let original = try reference.transform(data, whiten: true)
            let result = try fit.transform(scaled, whiten: true)
            for row in data.indices {
                for axis in 0..<4 {
                    let a = Double(original[row][axis]), b = Double(result[row][axis])
                    #expect(a.isFinite && b.isFinite && abs(a - b) <= 5e-4 * max(1, abs(a), abs(b)))
                }
            }
        }
    }

    @Test(arguments: [false, true])
    func fittedSmallestActiveAxisNearNormalBoundary(_ swift: Bool) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            let normal = Double(Float.leastNormalMagnitude)
            let epsilon = Double(Float.ulpOfOne)
            let boundary = normal / epsilon
            // Four sign combinations give independent sample variances 4a²/3 and 4b²/3.
            let a = Float((0.75 * boundary).squareRoot() * 1.0005)
            let b = Float(Double(a) * (epsilon * 1.005).squareRoot())
            let values: [[Float]] = [[a, b], [a, -b], [-a, b], [-a, -b]]
            let rows = values.map { DynamicVector($0) }
            let fit = try PCAModel.fit(rows, components: 2)
            let largest = Double(fit.explainedVariance[0])
            let retained = Double(fit.explainedVariance[1])
            #expect(largest > boundary && largest < 1.002 * boundary)
            #expect(retained > largest * epsilon && retained < 1.007 * normal)
            let white = try fit.transform(rows, whiten: true)
            for axis in 0..<2 {
                #expect(abs(PCAWhiteningOracle.variance(white, component: axis) - 1) < 2e-5)
            }
            let single = try fit.transform(values[0], whiten: true)
            #expect(single.map(\.bitPattern) == white[0].map(\.bitPattern))
        }
    }

    @Test func subnormalCutoffMustBeMultipliedInDouble() throws {
        let largest: Float = Float.leastNormalMagnitude * 0.75
        let smallest = Float.leastNonzeroMagnitude
        // The exact relative cutoff is 0.75 * smallest; Float rounding would
        // raise it to smallest and incorrectly discard the second component.
        let model = PCAExtensionFixtures.model(variances: [largest, smallest])
        let values = [Float(Double(largest).squareRoot()), Float(Double(smallest).squareRoot())]
        let result = try model.transform(values, whiten: true)
        #expect(abs(Double(result[0]) - 1) < 1e-6)
        #expect(abs(Double(result[1]) - 1) < 1e-6)
        #expect(result.allSatisfy { $0.isFinite })
    }

    @Test(arguments: [false, true])
    func publishedVarianceUnderflowZerosTheComponent(_ swift: Bool) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            let data = [DynamicVector([Float(-1e-30)]), DynamicVector([Float(1e-30)])]
            let model = try PCAModel.fit(data, components: 1)
            #expect(model.totalVariance > 0)
            let output = try model.transform(data, whiten: true)
            #expect(output.allSatisfy { $0[0].bitPattern == Float(0).bitPattern })
            #expect(try model.transform([Float(1)], whiten: true)[0].bitPattern == Float(0).bitPattern)
        }
    }

    @Test(arguments: [false, true])
    func zeroSpectrumStillValidatesBothInputs(_ swift: Bool) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            let model = try PCAModel.fit(Array(repeating: DynamicVector([Float(7), 7]), count: 3), components: 2)
            for invalid in [Float.nan, .infinity, -.infinity] {
                let single = try PCAExtensionFixtures.error { _ = try model.transform([invalid, 1], whiten: true) }
                let batch = try PCAExtensionFixtures.error { _ = try model.transform([DynamicVector([invalid, 1])], whiten: true) }
                #expect(single.kind == .invalidData && batch.kind == .invalidData)
            }
            let shape = try PCAExtensionFixtures.error { _ = try model.transform([Float](), whiten: true) }
            #expect(shape.kind == .dimensionMismatch)
            let ragged = [DynamicVector([Float.nan, 1]), DynamicVector([Float(1)])]
            let batchShape = try PCAExtensionFixtures.error { _ = try model.transform(ragged, whiten: true) }
            #expect(batchShape.kind == .dimensionMismatch)
            #expect(try model.transform([DynamicVector](), whiten: true).isEmpty)
            let finite = try model.transform([Float(100), -100], whiten: true)
            #expect(finite.allSatisfy { $0.bitPattern == Float(0).bitPattern })
        }
    }

    @Test(arguments: [false, true])
    func roundedFloatDeterminesWhiteningOverflow(_ swift: Bool) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            let training = [Float(-1), 0, 1].map { DynamicVector([$0]) }
            let model = try PCAModel.fit(training, components: 1)
            let variance = try #require(model.explainedVariance.first)
            let largest = Float.greatestFiniteMagnitude
            let quotient = Double(largest) / Double(variance).squareRoot()
            #expect(variance.bitPattern == Float(1).nextDown.bitPattern)
            #expect(quotient > Double(largest) && Float(quotient).bitPattern == largest.bitPattern)
            let single = try model.transform([largest], whiten: true)
            let batch = try model.transform([DynamicVector([largest])], whiten: true)
            #expect(single.map(\.bitPattern) == [largest.bitPattern])
            #expect(batch.map { $0.map(\.bitPattern) } == [[largest.bitPattern]])

            let smaller = variance.nextDown
            let overflowing = PCAExtensionFixtures.model(variances: [smaller])
            #expect(Float(Double(largest) / Double(smaller).squareRoot()).isInfinite)
            let singleError = try PCAExtensionFixtures.error { _ = try overflowing.transform([largest], whiten: true) }
            let batchError = try PCAExtensionFixtures.error {
                _ = try overflowing.transform([DynamicVector([Float(0)]), DynamicVector([largest])], whiten: true)
            }
            for (error, row) in [(singleError, "0"), (batchError, "1")] {
                #expect(error.kind == .operationFailed)
                #expect(error.context.additionalInfo["reason"] == "whiteningResultNotRepresentable")
                #expect(error.context.additionalInfo["row"] == row && error.context.additionalInfo["component"] == "0")
            }
        }
    }

    @Test(arguments: [false, true])
    func activeOverflowIdentifiesItsRowAndComponent(_ swift: Bool) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            let model = try PCAModel.fit([DynamicVector([Float(-1e-10)]), DynamicVector([Float(1e-10)])], components: 1)
            let value = Float.greatestFiniteMagnitude
            #expect(try model.transform([value])[0].isFinite)
            let single = try PCAExtensionFixtures.error { _ = try model.transform([value], whiten: true) }
            let batch = try PCAExtensionFixtures.error {
                _ = try model.transform([DynamicVector([Float(0)]), DynamicVector([value])], whiten: true)
            }
            for (error, row) in [(single, "0"), (batch, "1")] {
                #expect(error.kind == .operationFailed)
                #expect(error.context.additionalInfo["reason"] == "whiteningResultNotRepresentable")
                #expect(error.context.additionalInfo["row"] == row)
                #expect(error.context.additionalInfo["component"] == "0")
            }
        }
    }

    @Test(arguments: [false, true])
    func secondAxisOverflowReportsTheOffendingComponent(_ swift: Bool) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            let rows = [Float(-1), 1].flatMap { x in
                [Float(-0.25), 0.25].map { y in DynamicVector([x, y]) }
            }
            let model = try PCAModel.fit(rows, components: 2)
            let query: [Float] = [0, .greatestFiniteMagnitude]
            let raw = try model.transform(query)
            #expect(raw[1].magnitude.bitPattern == Float.greatestFiniteMagnitude.bitPattern)
            let single = try PCAExtensionFixtures.error { _ = try model.transform(query, whiten: true) }
            let batch = try PCAExtensionFixtures.error {
                _ = try model.transform([DynamicVector([Float(0), 0]), DynamicVector(query)], whiten: true)
            }
            for (error, row) in [(single, "0"), (batch, "1")] {
                #expect(error.kind == .operationFailed)
                #expect(error.context.additionalInfo["reason"] == "whiteningResultNotRepresentable")
                #expect(error.context.additionalInfo["row"] == row)
                #expect(error.context.additionalInfo["component"] == "1")
            }
        }
    }

    @Test func projectionFailuresRemainProjectionFailures() throws {
        let model = try PCAModel.fit([DynamicVector([Float(-1), -1]), DynamicVector([Float(1), 1])], components: 1)
        let values = [Float.greatestFiniteMagnitude, Float.greatestFiniteMagnitude]
        let legacySingle = try PCAExtensionFixtures.error { _ = try model.transform(values) }
        let newSingle = try PCAExtensionFixtures.error { _ = try model.transform(values, whiten: true) }
        let legacyBatch = try PCAExtensionFixtures.error { _ = try model.transform([DynamicVector(values)]) }
        let newBatch = try PCAExtensionFixtures.error { _ = try model.transform([DynamicVector(values)], whiten: true) }
        for (old, new) in [(legacySingle, newSingle), (legacyBatch, newBatch)] {
            #expect(old.kind == .operationFailed && new.kind == .operationFailed)
            #expect(old.context.additionalInfo["message"] == new.context.additionalInfo["message"])
            #expect(new.context.additionalInfo["reason"] != "whiteningResultNotRepresentable")
        }
    }

    @Test(arguments: [false, true])
    func zeroVarianceWhiteningPreservesProjectionOverflow(_ swift: Bool) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            // The diagonal has sample variance 4a² = 2^-158, which rounds to zero in Float.
            let a: Float = 0x1p-80
            let model = try PCAModel.fit([DynamicVector([-a, -a]), DynamicVector([a, a])], components: 1)
            let axis = model.components
            try #require(axis.count == 2)
            #expect(model.mean.allSatisfy { $0.isZero })
            #expect(abs(axis[0] - axis[1]) < 2e-6)
            #expect(abs(axis[0].magnitude - Float(0.5).squareRoot()) < 2e-6)
            #expect(model.explainedVariance.map(\.bitPattern) == [Float.zero.bitPattern])
            #expect(model.explainedVarianceRatio[0] > 0.99)

            let valid: [Float] = [1, 1]
            let first = DynamicVector(valid)
            for value in [try model.transform(valid)[0], try model.transform([first])[0][0]] {
                #expect(value.isFinite && !value.isZero)
            }
            #expect(try model.transform(valid, whiten: true)[0].bitPattern == Float.zero.bitPattern)
            #expect(try model.transform([first], whiten: true)[0][0].bitPattern == Float.zero.bitPattern)

            let largest = Float.greatestFiniteMagnitude
            let projection = Double(largest) * (Double(axis[0]) + Double(axis[1]))
            #expect(projection.isFinite && abs(projection) > Double(largest))
            let query = [largest, largest]
            let batch = [first, DynamicVector(query)]
            let plainSingle = try PCAExtensionFixtures.error { _ = try model.transform(query) }
            let whiteSingle = try PCAExtensionFixtures.error { _ = try model.transform(query, whiten: true) }
            let plainBatch = try PCAExtensionFixtures.error { _ = try model.transform(batch) }
            let whiteBatch = try PCAExtensionFixtures.error { _ = try model.transform(batch, whiten: true) }
            for (stage, plain, white) in [
                ("single projection", plainSingle, whiteSingle), ("batch projection", plainBatch, whiteBatch)
            ] {
                #expect(plain.kind == .operationFailed && white.kind == .operationFailed)
                let message = try #require(plain.context.additionalInfo["message"])
                #expect(message.contains(stage))
                #expect(white.context.additionalInfo["message"] == message)
                #expect(white.context.additionalInfo["reason"] != "whiteningResultNotRepresentable")
            }
        }
    }
}
