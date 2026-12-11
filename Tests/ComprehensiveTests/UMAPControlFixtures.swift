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

    func capture() throws -> (graph: KNNGraph, layout: UMAPResult) {
        let data = vectors()
        let layoutConfig = config
        let graph = try KNNGraph.bruteForce(data, neighbors: layoutConfig.neighbors)
        let layout = try Operations.umap(data, dimensions: dimensions, graph: graph, config: layoutConfig)
        try requireVectorFit(layout)
        return (graph, layout)
    }

    // The same client is built three times. Independently fit from the specified
    // vectors and configuration so a common call-site mistake fails on each runner.
    func requireVectorFit(_ captured: UMAPResult) throws {
        let expected = try Operations.umap(vectors(), dimensions: dimensions, config: config)
        guard captured.coordinates.map(\.bitPattern) == expected.coordinates.map(\.bitPattern) else {
            throw VectorError.invalidData("\(rawValue) capture differs from the vector fit at \(config.epochs ?? 0) epochs")
        }
    }
}
