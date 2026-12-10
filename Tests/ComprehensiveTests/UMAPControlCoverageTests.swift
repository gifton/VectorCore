import Testing
@testable import VectorCore

@Suite
struct UMAPControlCoverageTests {
    @Test func pcaControlUsesRandomizedSketch() throws {
        let fixture = UMAPControlFixture.pcaSketch
        let capture = try fixture.capture()
        let vectors = fixture.vectors()
        let features = try #require(vectors.first?.scalarCount)
        let width = try PCAShape.fit(rows: capture.layout.pointCount, dimension: features, components: capture.layout.dimension,
                                     config: PCAConfig(seed: fixture.config.seed), flatCount: vectors.count * features)
        #expect(fixture.config.initialization == .pca)
        #expect(width < min(vectors.count, features))
        let graphOnly = try Operations.umap(graph: capture.graph, dimensions: fixture.dimensions, config: fixture.config)
        #expect(throws: VectorError.self) { try fixture.requireVectorFit(graphOnly) }
    }

    @Test func graphControlCrossesBlocksAndPrunesPositiveEdges() throws {
        let fixture = UMAPControlFixture.prunedMultiblock
        let vectors = fixture.vectors()
        let config = fixture.config
        let capture = try fixture.capture()
        var boundaries: [Int] = []
        let graph = try KNNGraph.bruteForce(vectors, neighbors: config.neighbors,
                                            execution: UMAPExecutionContext(progress: { event in
            if event.stage == .graph && event.completed > 0 && event.completed < event.total {
                boundaries.append(event.completed)
            }
        }))
        #expect(!boundaries.isEmpty)
        #expect(capture.graph.rowOffsets == graph.rowOffsets)
        #expect(capture.graph.neighborIndices == graph.neighborIndices)
        #expect(capture.graph.distances.map(\.bitPattern) == graph.distances.map(\.bitPattern))
        let epochs = try #require(config.epochs)
        #expect(epochs > 10)
        let weights = try FuzzySimplicialSet.build(capture.graph).weights
        let maximum = try #require(weights.max())
        let cutoff = Double(maximum) / Double(epochs)
        #expect(weights.contains { $0 > 0 && Double($0) < cutoff })
        var shortened = config
        shortened.epochs = 7
        let early = try Operations.umap(vectors, dimensions: fixture.dimensions, graph: capture.graph, config: shortened)
        #expect(throws: VectorError.self) { try fixture.requireVectorFit(early) }
    }
}
