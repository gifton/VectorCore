import Testing
import VectorCore

@Suite
struct KNNEuclideanOverflowTests {
    private let scale: Float = 0x1p62

    private func scaled(_ values: [Float]) -> [DynamicVector] {
        values.map { DynamicVector([$0 * scale]) }
    }

    private func expectFailure<T>(_ stage: String, sourceLocation: SourceLocation = #_sourceLocation,
                                  _ build: () throws -> T) throws {
        do {
            _ = try build()
            Issue.record("Accepted a nonfinite \(stage)", sourceLocation: sourceLocation)
        } catch let error as VectorError {
            #expect(error.kind == .operationFailed, sourceLocation: sourceLocation)
            #expect(error.context.additionalInfo["message"]?.contains(stage) == true, sourceLocation: sourceLocation)
        }
    }

    @Test(arguments: [
        [3, 2, 1, 3, 0] as [Float], [3, 2, 1, 0, 3], [3, 3, 2, 1, 0], [0, 3, 1, 2, 3],
        [3, 2, 1, 2.75, 0],   // Both terms overflow even without a duplicate.
        [3, 2.65625, 2, 1, 0], // Only the norm sum overflows for the closest pair.
        [2, 1, 0, -1, -2]      // The endpoints overflow on subtraction and neither is in the other's top two.
    ])
    func rejectsNonfiniteScoresBeforeSelection(values: [Float]) throws {
        let vectors = scaled(values)
        #expect(values.allSatisfy { ($0 * scale * ($0 * scale)).isFinite })
        try expectFailure("squared distance") { try KNNGraph.bruteForce(vectors, neighbors: 2) }
        try expectFailure("squared distance") { try KNNGraph.bruteForce(vectors, neighbors: 2, metric: .euclidean) }
    }

    @Test func rejectsOverflowInSquaredNorm() throws {
        try expectFailure("squared norm") { try KNNGraph.bruteForce(scaled([0, 1, 2, 4]), neighbors: 2) }
        let large = DynamicVector([3 * scale, 3 * scale])
        try expectFailure("squared norm") {
            try KNNGraph.bruteForce([DynamicVector([0, 0]), large], neighbors: 1, metric: .euclidean)
        }
    }

    @Test func nonfiniteCoordinatesRemainInvalidData() throws {
        for value: Float in [.nan, .infinity, -.infinity] {
            do {
                _ = try KNNGraph.bruteForce(scaled([0, 1, value]), neighbors: 1)
                Issue.record("Accepted a nonfinite coordinate")
            } catch let error as VectorError {
                #expect(error.kind == .invalidData)
            }
        }
    }

    @Test(arguments: [0, 255, 256])
    func fitStopsInAffectedGraphBlock(start: Int) throws {
        let vectors = scaled(Array(repeating: 0, count: start) + [3, 2, 1, 3, 0])
        let config = UMAPConfig(neighbors: 2, epochs: 1, initialization: .random, metric: .euclidean)
        var events: [UMAPProgress] = []
        try expectFailure("squared distance") {
            try Operations.umap(vectors, config: config) { events.append($0) }
        }
        let completed = start < 256 ? [0] : [0, 256]
        #expect(events == completed.map { UMAPProgress(stage: .graph, completed: $0, total: vectors.count) })
    }

    @Test func onlyBuiltGraphRejectsOverflow() throws {
        let vectors = scaled([3, 2, 1, 3, 0])
        let config = UMAPConfig(neighbors: 2, epochs: 1, initialization: .random)
        try expectFailure("squared distance") { try Operations.umap(vectors, config: config) }
        let supplied = try UMAPProgressFixtures.ring(count: vectors.count)
        let result = try Operations.umap(vectors, graph: supplied, config: config)
        let graphOnly = try Operations.umap(graph: supplied, config: config)
        #expect(result.coordinates.map(\.bitPattern) == graphOnly.coordinates.map(\.bitPattern))
    }

    @Test func finiteScoresExcludeSelfAndRetainIndexTies() throws {
        // Direct scalar differences are exactly representable for these dyadic controls.
        let nearLimit = Float(0x1p64).nextDown
        #expect((nearLimit * nearLimit).isFinite)
        #expect(!(2 * (nearLimit * nearLimit)).isFinite)
        for values: [Float] in [[3, 2, 1, 3, 0], [3 * scale, 2 * scale, scale, 0], [nearLimit, 0]] {
            let k = min(2, values.count - 1)
            let graph = try KNNGraph.bruteForce(values.map { DynamicVector([$0]) }, neighbors: k)
            for i in values.indices {
                let distances = values.map { abs(Double(values[i]) - Double($0)) }
                let expected = values.indices.filter { $0 != i }.sorted {
                    let a = distances[$0], b = distances[$1]
                    return a < b || (a.bitPattern == b.bitPattern && $0 < $1)
                }.prefix(k)
                let range = graph.neighborRange(of: i)
                #expect(Array(graph.neighborIndices[range]) == expected.map(Int32.init))
                #expect(graph.distances[range].map(\.bitPattern) == expected.map { Float(distances[$0]).bitPattern })
            }
        }
    }
}
