import Foundation
import Testing
@testable import VectorCore

@Suite struct PCAIdenticalRowsTests {
    @Test func roundedCenterCannotSupplyVariance() throws {
        // Use the ratio from the 536,870,945-row public fit, with two zero
        // axes to exercise equality across coordinates and both signs of zero.
        let value: Float = 16_777_215
        let panel: [Float] = [value, value, value, 0, -Float.zero, 0, 1, 1, 1]
        let model = PCAExtensionFixtures.model(variances: [Float(bitPattern: 0x22800001), 0, 0],
                                               ratios: [Float(1).nextUp, 0, 0], total: 0x1p-58)
        for target: Float in [.leastNonzeroMagnitude, 0.5, 1] {
            let selection = PCAVarianceSelection(target: target, centered: true, sampleCount: 536_870_945)
            try expectZeroMiss(target: target, cap: 3) {
                _ = try selection.select(from: panel, rows: 3) { model }
            }
        }
        let selection = PCAVarianceSelection(target: 1, centered: true, sampleCount: 536_870_945)
        for column in 0..<3 {
            var neighbor = panel
            let last = column * 3 + 2
            neighbor[last] = neighbor[last].nextUp
            let selected = try selection.select(from: neighbor, rows: 3) { model }
            PCAExtensionFixtures.expectPrefix(selected, of: model, count: 1)
        }
    }

    @Test(arguments: [false, true], [(1 << 29) - 1, 1 << 29, (1 << 29) + 1])
    func centeredDispatchAtExactRepetitionLimit(_ centered: Bool, _ count: Int) throws {
        let model = PCAExtensionFixtures.model(variances: [1], ratios: [1], total: 1)
        let selection = PCAVarianceSelection(target: 0.5, centered: centered, sampleCount: count)
        let run = { try selection.select(from: [7, 7], rows: 2) { model } }
        if centered && count == (1 << 29) + 1 {
            try expectZeroMiss(target: 0.5, cap: 1) { _ = try run() }
        } else {
            PCAExtensionFixtures.expectPrefix(try run(), of: model, count: 1)
        }
    }

    @Test func cappedFitFailurePrecedesIdentityDiagnostic() throws {
        final class Sentinel: Error {}
        let failure = Sentinel()
        let selection = PCAVarianceSelection(target: 0.5, centered: true, sampleCount: 536_870_945)
        do {
            _ = try selection.select(from: [7, 7], rows: 2) { throw failure }
            Issue.record("Expected the capped fit failure")
        } catch {
            #expect((error as? Sentinel) === failure)
        }
    }

    @Test func interiorDifferencePreservesPrefixAndMiss() throws {
        let panel: [Float] = [0, 0, 0, 1, Float(1).nextUp, 1]
        let model = PCAExtensionFixtures.model(variances: [4, 2], ratios: [0.5, 0.25], total: 8)
        let hit = PCAVarianceSelection(target: 0.75, centered: true, sampleCount: 536_870_945)
        PCAExtensionFixtures.expectPrefix(try hit.select(from: panel, rows: 3) { model }, of: model, count: 2)
        let miss = PCAVarianceSelection(target: 0.875, centered: true, sampleCount: 536_870_945)
        let error = try PCAExtensionFixtures.error { _ = try miss.select(from: panel, rows: 3) { model } }
        let info = error.context.additionalInfo
        #expect(error.kind == .operationFailed && info["reason"] == "varianceTargetNotReached")
        #expect(info["cumulativeRatio"] == "0.75" && info["totalVariance"] == "8.0")
        #expect(info["varianceTarget"] == "0.875" && info["maxComponents"] == "2")
    }

    @Test func comparesOneBorrowedRowAtATime() throws {
        let row = BorrowCheckedRow(repeating: 16_777_215)
        let rows = Array(repeating: row, count: 4)
        #expect(try PCAModel.fit(rows, components: 1).componentCount == 1)
        #expect(row.cell.readCount == 4)
        let selection = PCAVarianceSelection(target: 0.5, centered: true, sampleCount: 536_870_945)
        try expectZeroMiss(target: 0.5, cap: 1) {
            _ = try PCAModel.fit(rows, components: 1, config: PCAConfig(), countParameter: "maxComponents",
                                 selection: selection)
        }
        #expect(row.cell.readCount == 8)
    }

    @Test(arguments: [false, true], [false, true])
    func providerMutationUsesCapturedPanel(_ swift: Bool, _ initiallyEqual: Bool) throws {
        try PCAExtensionFixtures.withProvider(swift) {
            let rows = [BorrowCheckedRow(repeating: 0), BorrowCheckedRow(repeating: initiallyEqual ? 0 : 2)]
            let last = rows[1]
            let replacement: Float = initiallyEqual ? 2 : 0
            let provider = UpdatingProvider(base: Operations.linearAlgebraProvider) { last.storage = replacement }
            let selection = PCAVarianceSelection(target: 0.5, centered: true, sampleCount: 536_870_945)
            try Operations.$linearAlgebraProvider.withValue(provider) {
                let run = {
                    try PCAModel.fit(rows, components: 1, config: PCAConfig(), countParameter: "maxComponents",
                                     selection: selection)
                }
                if initiallyEqual {
                    try expectZeroMiss(target: 0.5, cap: 1) { _ = try run() }
                } else {
                    let result = try run()
                    #expect(result.componentCount == 1 && result.mean == [1])
                    #expect(result.explainedVarianceRatio[0] >= 0.5)
                }
                #expect(last.storage == replacement)
                #expect(rows.map { $0.cell.readCount } == [1, 1])

                // A short constant fit ordinarily has a zero spectrum. Supply the
                // measured positive residual so changing its backing cell could
                // incorrectly create a selectable component.
                if initiallyEqual {
                    last.storage = 0
                    let panel = try PCAModel.flattenColumnMajor(rows, count: 2, dimension: 1)
                    let residual = PCAExtensionFixtures.model(variances: [0x1p-58], ratios: [Float(1).nextUp], total: 0x1p-58)
                    try expectZeroMiss(target: 0.5, cap: 1) {
                        _ = try selection.select(from: panel, rows: 2) {
                            _ = try PCAModel.fit(columnMajor: panel, rows: 2, dimension: 1, components: 1, config: PCAConfig())
                            return residual
                        }
                    }
                    #expect(last.storage == 2 && rows.map { $0.cell.readCount } == [2, 2])
                }
            }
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
            let expectedProjection = try uncentered.transform(rows)
            #expect(energy.projected == expectedProjection)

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

private final class RowCell: @unchecked Sendable {
    private let lock = NSLock()
    private var coordinate: Float
    private var reads = 0

    init(_ value: Float) { coordinate = value }
    var value: Float {
        get { lock.withLock { coordinate } }
        set { lock.withLock { coordinate = newValue } }
    }
    var readCount: Int { lock.withLock { reads } }
    func read() -> Float {
        lock.withLock {
            reads += 1
            return coordinate
        }
    }
}

private struct BorrowCheckedRow: VectorProtocol {
    typealias Scalar = Float
    @TaskLocal private static var hasActiveRead = false
    let cell: RowCell
    var scalarCount: Int { 1 }
    var storage: Float {
        get { cell.value }
        nonmutating set { cell.value = newValue }
    }

    init() { cell = RowCell(0) }
    init(repeating value: Float) { cell = RowCell(value) }
    init(_ values: [Float]) throws {
        guard values.count == 1 else { throw VectorError.dimensionMismatch(expected: 1, actual: values.count) }
        cell = RowCell(values[0])
    }
    init(from decoder: any Decoder) throws { cell = RowCell(try Float(from: decoder)) }
    func encode(to encoder: any Encoder) throws { try storage.encode(to: encoder) }
    static func == (lhs: Self, rhs: Self) -> Bool { lhs.storage == rhs.storage }
    func hash(into hasher: inout Hasher) { hasher.combine(storage) }
    func toArray() -> [Float] { [storage] }

    func withUnsafeBufferPointer<R>(_ body: (UnsafeBufferPointer<Float>) throws -> R) rethrows -> R {
        #expect(!Self.hasActiveRead, "PCA borrowed two input rows at the same time")
        return try Self.$hasActiveRead.withValue(true) {
            try withUnsafePointer(to: cell.read()) { try body(UnsafeBufferPointer(start: $0, count: 1)) }
        }
    }

    mutating func withUnsafeMutableBufferPointer<R>(_ body: (UnsafeMutableBufferPointer<Float>) throws -> R) rethrows -> R {
        var value = storage
        defer { storage = value }
        return try withUnsafeMutablePointer(to: &value) { try body(UnsafeMutableBufferPointer(start: $0, count: 1)) }
    }
}

private struct UpdatingProvider: LinearAlgebraProvider {
    let base: any LinearAlgebraProvider
    let afterSVD: @Sendable () -> Void

    func svdThin(_ a: [Float], rows: Int, columns: Int) throws -> SingularValueDecomposition {
        let result = try base.svdThin(a, rows: rows, columns: columns)
        afterSVD()
        return result
    }
    func qrThin(_ a: [Float], rows: Int, columns: Int) throws -> QRFactorization {
        try base.qrThin(a, rows: rows, columns: columns)
    }
    func symmetricEigen(_ a: [Float], dimension: Int, computeEigenvectors: Bool) throws -> SymmetricEigenDecomposition {
        try base.symmetricEigen(a, dimension: dimension, computeEigenvectors: computeEigenvectors)
    }
}
