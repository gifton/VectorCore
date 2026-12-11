import VectorCore

// This file is built unchanged against the alpha, the accepted API snapshot and the candidate.
enum PCAControlFixture: String, CaseIterable {
    case exactSmall, exactTall, exactSquare, sketchTall, sketchLarge, sketchWide, uncentered, noPower

    var shape: (rows: Int, columns: Int, count: Int) {
        switch self {
        case .exactSmall: return (8, 6, 2)
        case .exactTall: return (40, 10, 4)
        case .exactSquare: return (12, 12, 11)
        case .sketchLarge: return (600, 64, 5)
        case .sketchWide: return (20, 64, 3)
        case .sketchTall: return (300, 24, 2)
        case .uncentered, .noPower: return (300, 24, 3)
        }
    }

    var config: PCAConfig {
        PCAConfig(oversampling: self == .noPower ? 4 : 8, powerIterations: self == .noPower ? 0 : 2,
                  center: self != .uncentered, seed: 31)
    }

    func vectors() -> [DynamicVector] {
        var state: UInt32 = 777
        return (0..<shape.rows).map { _ in
            DynamicVector((0..<shape.columns).map { _ -> Float in
                state = state &* 1664525 &+ 1013904223
                return Float(Int((state >> 8) % 2001) - 1000) / 257
            })
        }
    }

    func capture() throws -> [String: [UInt64]] {
        let data = vectors()
        let fit = try PCAModel.fit(data, components: shape.count, config: config)
        let oneShot = try Operations.pca(data, components: shape.count, config: config)
        func modelWords(_ model: PCAModel, prefix: String) throws -> [String: [UInt64]] {
            guard model.inputDimension == shape.columns, model.componentCount == shape.count else {
                throw VectorError.invalidData("\(rawValue) \(prefix) model shape changed")
            }
            return [prefix + ".mean": model.mean.map(\.bitPattern),
                    prefix + ".components": model.components.map { UInt64($0.bitPattern) },
                    prefix + ".variance": model.explainedVariance.map { UInt64($0.bitPattern) },
                    prefix + ".ratio": model.explainedVarianceRatio.map { UInt64($0.bitPattern) }]
        }
        func projectionWords(_ rows: [[Float]]) throws -> [UInt64] {
            guard rows.count == shape.rows, rows.allSatisfy({ $0.count == shape.count }) else {
                throw VectorError.invalidData("\(rawValue) projection shape changed")
            }
            return rows.flatMap { $0.map { UInt64($0.bitPattern) } }
        }
        var words = try modelWords(fit, prefix: "fit")
        words.merge(try modelWords(oneShot.model, prefix: "oneShot"), uniquingKeysWith: { first, _ in first })
        words["batch"] = try projectionWords(fit.transform(data))
        words["single"] = try projectionWords(data.map { try fit.transform($0.toArray()) })
        words["oneShot.projected"] = try projectionWords(oneShot.projected)
        return words
    }
}
