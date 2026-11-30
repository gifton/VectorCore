import Testing
@testable import VectorCore

@Suite
struct BipartiteKNNBuilderTests {
    @Test func euclideanDistancesHaveAnalyticOrdering() throws {
        let graph = try BipartiteKNNGraph.bruteForce(UMAPPlacementFixtures.rows([[3, 4]]),
                                                    referenceVectors: UMAPPlacementFixtures.rows([[0, 0], [3, 0]]),
                                                    neighbors: 2)
        #expect(graph.neighborIndices == [1, 0])
        #expect(graph.distances.map(\.bitPattern) == [4.0, 5.0].map(\.bitPattern))
        #expect(graph.rowOffsets == [0, 2])
    }

    @Test func cosineAxesHaveAnalyticDistances() throws {
        let graph = try BipartiteKNNGraph.bruteForce(UMAPPlacementFixtures.rows([[3, 0], [0, 2]]),
                                                    referenceVectors: UMAPPlacementFixtures.rows([[1, 0], [0, 7], [-4, 0]]),
                                                    neighbors: 3, metric: .cosine)
        #expect(graph.neighborIndices == [0, 1, 2, 1, 0, 2])
        #expect(graph.distances.map(\.bitPattern) == [0.0, 1, 2, 0, 1, 1].map(\.bitPattern))
    }

    @Test func tiesKeepLowestIndexAndNeighborCountIsClamped() throws {
        let queries = UMAPPlacementFixtures.rows([[0, 0], [1, 0]])
        let references = UMAPPlacementFixtures.rows([[1, 0], [-1, 0], [0, 1]])
        let graph = try BipartiteKNNGraph.bruteForce(queries, referenceVectors: references, neighbors: 2)
        #expect(graph.neighborIndices == [0, 1, 0, 2])
        let all = try BipartiteKNNGraph.bruteForce(queries, referenceVectors: references, neighbors: Int.max)
        #expect(all.rowOffsets == [0, 3, 6])
        #expect(all.neighborIndices == [0, 1, 2, 0, 2, 1])
        let one = try BipartiteKNNGraph.bruteForce(queries, referenceVectors: Array(references.prefix(1)), neighbors: 15)
        #expect(one.neighborIndices == [0, 0])
        #expect(one.distances.map(\.bitPattern) == [1.0, 0].map(\.bitPattern))
    }

    @Test func builderPacksBorrowedRowsWithoutAllocatingSubscriptCalls() throws {
        let witness = PlacementAccessWitness()
        let queries = [PlacementAccessVector([3, 4], witness: witness)]
        let references = [PlacementAccessVector([0, 0], witness: witness), PlacementAccessVector([3, 0], witness: witness)]
        let graph = try BipartiteKNNGraph.bruteForce(queries, referenceVectors: references, neighbors: 2)
        #expect(graph.neighborIndices == [1, 0])
        #expect(witness.snapshot["borrow"] == 3)
        #expect(witness.snapshot["array"] == nil)
        #expect(witness.snapshot["mutable"] == nil)
    }

    @Test func builderProgressAndEmptyQueries() throws {
        let references = UMAPPlacementFixtures.rows([[1, 0]])
        var events: [UMAPPlacementProgress] = []
        _ = try BipartiteKNNGraph.bruteForce(references, referenceVectors: references, neighbors: 1) { events.append($0) }
        #expect(events.map(\.stage) == [.preparation, .preparation, .graph, .graph])
        #expect(events.map(\.completed) == [0, 1, 0, 1])
        events.removeAll()
        let empty = try BipartiteKNNGraph.bruteForce([DynamicVector](), referenceVectors: references,
                                                    neighbors: 1) { events.append($0) }
        #expect(empty.queryCount == 0 && events.isEmpty)
    }
}
