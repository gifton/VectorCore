import Foundation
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

    @Test func obliqueCosinePairsUseNormalizedComponents() throws {
        let graph = try BipartiteKNNGraph.bruteForce(UMAPPlacementFixtures.rows([[1, 1]]),
            referenceVectors: UMAPPlacementFixtures.rows([[1, 0], [3, 3], [2, 2.1]]), neighbors: 3, metric: .cosine)
        let y = Double(Float(2.1))
        let expected = [0, 1 - (2 + y) / sqrt(2 * (4 + y * y)), 1 - 1 / sqrt(2.0)]
        #expect(graph.neighborIndices == [1, 2, 0])
        #expect(graph.distances[0].isZero)
        for (actual, analytical) in zip(graph.distances, expected) { #expect(abs(actual - analytical) < 1e-15) }

        // (1, 5) normalized in Double has squared length 1 + one ulp.
        let norm = sqrt(26.0)
        let x = 1 / norm, normalizedY = 5 / norm
        #expect(x * x + normalizedY * normalizedY > 1)
        let pair = UMAPPlacementFixtures.rows([[1, 5]])
        let duplicate = try BipartiteKNNGraph.bruteForce(pair, referenceVectors: pair, neighbors: 1, metric: .cosine)
        #expect(duplicate.distances.map(\.bitPattern) == [Double.zero.bitPattern])
    }

    @Test func cosineRejectsNonfiniteDotBeforeClamping() throws {
        for dot in [Double.nan, .infinity, -.infinity] {
            do {
                _ = try UMAPPlacementDistances.cosineDistance(dot: dot, query: 0, reference: 1)
                Issue.record("Accepted nonfinite cosine dot \(dot)")
            } catch let error as VectorError {
                #expect(error.kind == .operationFailed)
                #expect(error.context.additionalInfo["message"]?.contains("query 0, reference 1") == true)
            }
        }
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
