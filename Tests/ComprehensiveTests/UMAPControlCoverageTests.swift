import Testing
@testable import VectorCore

@Suite
struct UMAPControlCoverageTests {
    @Test func pcaControlUsesRandomizedSketch() throws {
        let fixture = UMAPControlFixture.pcaSketch
        let vectors = fixture.vectors()
        let features = try #require(vectors.first?.scalarCount)
        let width = try PCAShape.fit(rows: vectors.count, dimension: features, components: fixture.dimensions,
                                     config: PCAConfig(seed: fixture.config.seed), flatCount: vectors.count * features)
        #expect(fixture.config.initialization == .pca)
        #expect(width < min(vectors.count, features))
    }

    @Test func graphControlCrossesBlocksAndPrunesPositiveEdges() throws {
        let fixture = UMAPControlFixture.prunedMultiblock
        let vectors = fixture.vectors()
        let config = fixture.config
        var boundaries: [Int] = []
        let graph = try KNNGraph.bruteForce(vectors, neighbors: config.neighbors,
                                            execution: UMAPExecutionContext(progress: { event in
            if event.stage == .graph && event.completed > 0 && event.completed < event.total {
                boundaries.append(event.completed)
            }
        }))
        #expect(!boundaries.isEmpty)
        let epochs = try #require(config.epochs)
        #expect(epochs > 10)
        let weights = try FuzzySimplicialSet.build(graph).weights
        let maximum = try #require(weights.max())
        let cutoff = Double(maximum) / Double(epochs)
        #expect(weights.contains { $0 > 0 && Double($0) < cutoff })
    }
}
