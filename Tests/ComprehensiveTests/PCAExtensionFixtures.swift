import Foundation
import Testing
@testable import VectorCore

enum PCAExtensionFixtures {
    // Orthogonal, zero-mean columns: sample variances (8/7) * [16, 4, 1, 0].
    static let diagonal: [DynamicVector] = (0..<8).map { i in
        DynamicVector([
            i & 1 == 0 ? Float(4) : -4,
            i & 2 == 0 ? Float(2) : -2,
            i & 4 == 0 ? Float(1) : -1,
            Float(0)
        ])
    }

    static func sample(rows: Int = 96, dimension: Int = 20) -> [DynamicVector] {
        var state: UInt64 = 51
        return (0..<rows).map { _ in
            DynamicVector((0..<dimension).map { j in
                state = state &* 6364136223846793005 &+ 1442695040888963407
                let uniform = Float(Int((state >> 33) % 1024) - 512) / 512
                return uniform / Float((j + 1) * (j + 1)) + 2
            })
        }
    }

    static func withProvider(_ swift: Bool, _ body: () throws -> Void) throws {
        if swift {
            try Operations.$linearAlgebraProvider.withValue(SwiftLinearAlgebraProvider(), operation: body)
        } else {
            try body()
        }
    }

    // Controlled model statistics isolate the prefix/cutoff mechanism from SVD rounding.
    static func model(variances: [Float], ratios: [Float]? = nil, total: Double = 1) -> PCAModel {
        let count = variances.count
        var axes = [Float](repeating: 0, count: count * count)
        for index in 0..<count { axes[index * count + index] = 1 }
        return PCAModel(mean: [Double](repeating: 0, count: count), components: axes,
                        explainedVariance: variances, explainedVarianceRatio: ratios ?? variances,
                        inputDimension: count, componentCount: count, totalVariance: total)
    }

    static func error(_ operation: () throws -> Void) throws -> VectorError {
        do {
            try operation()
            Issue.record("Expected a VectorError")
            throw NSError(domain: "missing expected VectorError", code: 1)
        } catch let error as VectorError {
            return error
        }
    }

    static func expectPrefix(_ selected: PCAModel, of full: PCAModel, count: Int) {
        #expect(selected.componentCount == count)
        #expect(selected.inputDimension == full.inputDimension)
        #expect(selected.mean.map(\.bitPattern) == full.mean.map(\.bitPattern))
        #expect(selected.components.map(\.bitPattern) == Array(full.components.prefix(count * full.inputDimension)).map(\.bitPattern))
        #expect(selected.explainedVariance.map(\.bitPattern) == Array(full.explainedVariance.prefix(count)).map(\.bitPattern))
        #expect(selected.explainedVarianceRatio.map(\.bitPattern) == Array(full.explainedVarianceRatio.prefix(count)).map(\.bitPattern))
        #expect(selected.totalVariance.bitPattern == full.totalVariance.bitPattern)
    }
}

final class PCAFactorizationCalls: @unchecked Sendable {
    private let lock = NSLock()
    private var svdRows: [Int] = []
    private var qrCount = 0

    func recordSVD(rows: Int) { lock.lock(); defer { lock.unlock() }; svdRows.append(rows) }
    func recordQR() { lock.lock(); defer { lock.unlock() }; qrCount += 1 }
    func snapshot() -> (svdRows: [Int], qrCount: Int) {
        lock.lock(); defer { lock.unlock() }
        return (svdRows, qrCount)
    }
}

struct PCARecordingProvider: LinearAlgebraProvider {
    let base: any LinearAlgebraProvider
    let calls: PCAFactorizationCalls

    func qrThin(_ a: [Float], rows: Int, columns: Int) throws -> QRFactorization {
        calls.recordQR()
        return try base.qrThin(a, rows: rows, columns: columns)
    }
    func svdThin(_ a: [Float], rows: Int, columns: Int) throws -> SingularValueDecomposition {
        calls.recordSVD(rows: rows)
        return try base.svdThin(a, rows: rows, columns: columns)
    }
    func symmetricEigen(_ a: [Float], dimension: Int, computeEigenvectors: Bool) throws -> SymmetricEigenDecomposition {
        try base.symmetricEigen(a, dimension: dimension, computeEigenvectors: computeEigenvectors)
    }
}
