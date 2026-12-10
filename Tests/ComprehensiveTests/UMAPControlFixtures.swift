import VectorCore

// This input is also compiled into the public-API client for all three revisions.
enum UMAPControlFixture: String, CaseIterable {
    case pcaSketch = "pca-sketch"
    case prunedMultiblock = "pruned-multiblock"

    var points: Int { self == .pcaSketch ? 300 : 513 }
    var features: Int { self == .pcaSketch ? 24 : 16 }
    var dimensions: Int { 2 }

    var config: UMAPConfig {
        UMAPConfig(neighbors: 15, epochs: self == .pcaSketch ? 7 : 12,
                   negativeSampleRate: 2, initialization: self == .pcaSketch ? .pca : .random, seed: 19)
    }

    func vectors() -> [DynamicVector] {
        var state: UInt32 = 12345
        return (0..<points).map { _ in
            DynamicVector((0..<features).map { _ -> Float in
                state = state &* 1664525 &+ 1013904223
                return Float(Int((state >> 8) % 2001) - 1000) / 257
            })
        }
    }
}
