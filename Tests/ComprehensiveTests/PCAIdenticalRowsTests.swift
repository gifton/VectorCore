import Testing
@testable import VectorCore

@Suite struct PCAIdenticalRowsTests {
    @Test func roundedCenterCannotSupplyVariance() throws {
        // Use the ratio from the 536,870,945-row public fit, with two zero
        // axes to exercise equality across coordinates and both signs of zero.
        let value: Float = 16_777_215
        let rows = [DynamicVector([value, 0, 1]), DynamicVector([value, -Float.zero, 1]),
                    DynamicVector([value, 0, 1])]
        let variance = Float(bitPattern: 0x22800001)
        let model = PCAExtensionFixtures.model(variances: [variance, 0, 0],
                                               ratios: [Float(1).nextUp, 0, 0], total: 0x1p-58)
        for target: Float in [.leastNonzeroMagnitude, 0.5, 1] {
            try expectZeroMiss(target: target, cap: 3) {
                _ = try model.retainingVariance(target, checkingCenteredRows: rows)
            }
        }
        for column in 0..<3 {
            var last = rows[2].toArray()
            last[column] = last[column].nextUp
            let neighbor = [rows[0], rows[1], DynamicVector(last)]
            let selected = try model.retainingVariance(1, checkingCenteredRows: neighbor)
            PCAExtensionFixtures.expectPrefix(selected, of: model, count: 1)
        }
    }

    @Test func comparesOneBorrowedRowAtATime() throws {
        let rows = Array(repeating: BorrowCheckedRow(repeating: 16_777_215), count: 4)
        let fixed = try PCAModel.fit(rows, components: 1)
        #expect(fixed.componentCount == 1)
        let residual = PCAExtensionFixtures.model(variances: [0x1p-58], ratios: [1], total: 0x1p-58)
        try expectZeroMiss(target: 0.5, cap: 1) {
            _ = try residual.retainingVariance(0.5, checkingCenteredRows: rows)
        }
    }

    @Test(arguments: [false, true])
    func publicTargetAndFixedCountOnConstantAndNeighbor(_ swift: Bool) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            let repeated = DynamicVector([Float(16_777_215), -Float.zero])
            var rows = Array(repeating: repeated, count: 33)
            rows[0] = DynamicVector([16_777_215, Float.zero])
            let fixed = try PCAModel.fit(rows, components: 1)
            #expect(fixed.mean == [16_777_215, 0])
            #expect(fixed.explainedVarianceRatio == [0])
            for target: Float in [.leastNonzeroMagnitude, 0.5, 1] {
                try expectZeroMiss(target: target, cap: 1) {
                    _ = try PCAModel.fit(rows, varianceTarget: target, maxComponents: 1)
                }
                try expectZeroMiss(target: target, cap: 1) {
                    _ = try Operations.pca(rows, varianceTarget: target, maxComponents: 1, whiten: true)
                }
            }

            let origin = PCAConfig(center: false)
            let uncentered = try PCAModel.fit(rows, components: 1, config: origin)
            let energy = try Operations.pca(rows, varianceTarget: 0.5, maxComponents: 1, config: origin)
            PCAExtensionFixtures.expectPrefix(energy.model, of: uncentered, count: 1)
            #expect(uncentered.explainedVarianceRatio[0] > 0.5)
            #expect(energy.projected == (try uncentered.transform(rows)))

            rows[32] = DynamicVector([16_777_215, 1])
            let neighbor = try PCAModel.fit(rows, components: 1)
            let selected = try PCAModel.fit(rows, varianceTarget: 0.5, maxComponents: 1)
            PCAExtensionFixtures.expectPrefix(selected, of: neighbor, count: 1)
            #expect(neighbor.explainedVariance[0] > 0)
        }
    }

    private func expectZeroMiss(target: Float, cap: Int, _ operation: () throws -> Void) throws {
        let error = try PCAExtensionFixtures.error(operation)
        #expect(error.kind == .operationFailed)
        let info = error.context.additionalInfo
        #expect(info["reason"] == "varianceTargetNotReached")
        #expect(info["varianceTarget"] == String(target))
        #expect(info["maxComponents"] == String(cap))
        #expect(info["cumulativeRatio"] == "0.0")
        #expect(info["totalVariance"] == "0.0")
        #expect(info["message"]?.contains("total variance is zero") == true)
    }
}

private struct BorrowCheckedRow: VectorProtocol {
    typealias Scalar = Float
    @TaskLocal private static var hasActiveRead = false
    var storage: Float
    var scalarCount: Int { 1 }

    init() { storage = 0 }
    init(repeating value: Float) { storage = value }
    init(_ values: [Float]) throws {
        guard values.count == 1 else { throw VectorError.dimensionMismatch(expected: 1, actual: values.count) }
        storage = values[0]
    }
    func toArray() -> [Float] { [storage] }

    func withUnsafeBufferPointer<R>(_ body: (UnsafeBufferPointer<Float>) throws -> R) rethrows -> R {
        #expect(!Self.hasActiveRead, "PCA borrowed two input rows at the same time")
        return try Self.$hasActiveRead.withValue(true) {
            try withUnsafePointer(to: storage) { try body(UnsafeBufferPointer(start: $0, count: 1)) }
        }
    }

    mutating func withUnsafeMutableBufferPointer<R>(_ body: (UnsafeMutableBufferPointer<Float>) throws -> R) rethrows -> R {
        try withUnsafeMutablePointer(to: &storage) { try body(UnsafeMutableBufferPointer(start: $0, count: 1)) }
    }
}
