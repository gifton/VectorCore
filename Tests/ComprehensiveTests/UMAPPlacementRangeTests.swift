import Testing
@testable import VectorCore

@Suite
struct UMAPPlacementRangeTests {
    @Test func finiteFloatExtremesProduceFiniteDoubleDistances() throws {
        let huge = Float.greatestFiniteMagnitude
        let tiny = Float.leastNonzeroMagnitude
        let far = try BipartiteKNNGraph.bruteForce(UMAPPlacementFixtures.rows([[huge]]),
                                                  referenceVectors: UMAPPlacementFixtures.rows([[-huge]]), neighbors: 1)
        #expect(far.distances[0].isFinite)
        #expect(far.distances[0].bitPattern == (2 * Double(huge)).bitPattern)
        let near = try BipartiteKNNGraph.bruteForce(UMAPPlacementFixtures.rows([[tiny]]),
                                                   referenceVectors: UMAPPlacementFixtures.rows([[0]]), neighbors: 1)
        #expect(near.distances[0].bitPattern == Double(tiny).bitPattern)
        let cosine = try BipartiteKNNGraph.bruteForce(UMAPPlacementFixtures.rows([[huge, tiny], [tiny, 0]]),
                                                     referenceVectors: UMAPPlacementFixtures.rows([[tiny, 0], [-huge, 0]]),
                                                     neighbors: 2, metric: .cosine)
        #expect(cosine.distances.allSatisfy { $0.isFinite && $0 >= 0 && $0 <= 2 })
        #expect(cosine.neighborIndices == [0, 1, 0, 1])
    }

    @Test func preflightValidatesEmptyQueriesAndUnusedReferences() {
        let empty: [DynamicVector] = []
        for references in [[], [[Float.nan]], [[]]] {
            #expect(throws: VectorError.self) {
                try BipartiteKNNGraph.bruteForce(empty, referenceVectors: UMAPPlacementFixtures.rows(references), neighbors: 1)
            }
        }
        #expect(throws: VectorError.self) {
            try BipartiteKNNGraph.bruteForce(empty, referenceVectors: UMAPPlacementFixtures.rows([[0]]),
                                            neighbors: 1, metric: .cosine)
        }
        #expect(throws: VectorError.self) {
            try BipartiteKNNGraph.bruteForce(UMAPPlacementFixtures.rows([[1]]),
                                            referenceVectors: UMAPPlacementFixtures.rows([[1], [.nan]]), neighbors: 1)
        }
        #expect(throws: VectorError.self) {
            try BipartiteKNNGraph.bruteForce(empty, referenceVectors: UMAPPlacementFixtures.rows([[1]]), neighbors: 0)
        }
    }

    @Test func shapeErrorsPrecedeFiniteErrorsAndFiniteErrorsPrecedeCosineZeros() {
        UMAPPlacementFixtures.errorContains("reference row 1 has inconsistent vector dimension") {
            _ = try BipartiteKNNGraph.bruteForce(UMAPPlacementFixtures.rows([[1, 2]]),
                                                referenceVectors: UMAPPlacementFixtures.rows([[.nan, 0], [1]]), neighbors: 1)
        }
        UMAPPlacementFixtures.errorContains("reference row 1") {
            _ = try BipartiteKNNGraph.bruteForce(UMAPPlacementFixtures.rows([[1, 2]]),
                                                referenceVectors: UMAPPlacementFixtures.rows([[0, 0], [.nan, 0]]),
                                                neighbors: 1, metric: .cosine)
        }
    }

    @Test func suppliedGraphReportsInvalidQueryLocation() throws {
        let graph = try BipartiteKNNGraph(queryCount: 2, referenceCount: 1, rowOffsets: [0, 1, 2],
                                          neighborIndices: [0, 0], distances: [1, 1])
        let cases: [([Float], String)] = [
            ([0, 0], "Cosine query row 1 is a zero vector"),
            ([1, .infinity], "Nonfinite query row 1, component 1"),
            ([1], "Placement query row 1 has inconsistent vector dimension")
        ]
        for (badQuery, message) in cases {
            do {
                _ = try Operations.umapPlacementStart(UMAPPlacementFixtures.rows([[1, 2], badQuery]),
                    referenceVectors: UMAPPlacementFixtures.rows([[1, 2]]), referenceCoordinates: [3, 4],
                    graph: graph, config: .init(metric: .cosine))
                Issue.record("Accepted invalid query: \(message)")
            } catch let error as VectorError {
                #expect(error.kind == .invalidData)
                #expect(error.context.additionalInfo["message"] == message)
            }
        }
    }

    @Test func borrowedLengthMismatchIsRejectedBeforeIndexing() {
        let invalid = PlacementAccessVector([1], witness: PlacementAccessWitness(), reportedCount: 2)
        UMAPPlacementFixtures.errorContains("buffer") {
            _ = try BipartiteKNNGraph.bruteForce(UMAPPlacementFixtures.rows([[1, 2]]), referenceVectors: [invalid], neighbors: 1)
        }
    }

    @Test func sizeProductsRejectOverflowWithoutAllocation() {
        for (queries, references, dimension) in [(Int.max, 1, 1), (1, 1, Int.max), (1, Int(Int32.max) + 1, 1), (-1, 1, 1)] {
            #expect(throws: VectorError.self) {
                try UMAPPlacementInput.checkedSizes(queries: queries, references: references, dimension: dimension, neighbors: 1)
            }
        }
    }
}
