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
}
