import Testing
@testable import VectorCore

@Suite
struct UMAPPlacementAuthorityTests {
    @Test func cosineScalarMultipleAndMembershipOneDoNotTriggerExactCopy() throws {
        let graph = try BipartiteKNNGraph(queryCount: 1, referenceCount: 2,
                                         rowOffsets: [0, 2], neighborIndices: [0, 1], distances: [0, 0])
        let result = try Operations.umapPlacementStart(UMAPPlacementFixtures.rows([[3, 0]]),
                                                       referenceVectors: UMAPPlacementFixtures.rows([[1, 0], [0, 1]]),
                                                       referenceCoordinates: [0, 0, 10, 10], graph: graph,
                                                       config: UMAPPlacementConfig(metric: .cosine))
        #expect(result.coordinates.map(\.bitPattern) == [Float(5), 5].map(\.bitPattern))
    }

    @Test func nonmatchingSuppliedRowsIgnoreRecomputedDistancesAndConfiguredDegree() throws {
        let graph = try BipartiteKNNGraph(queryCount: 1, referenceCount: 2,
                                         rowOffsets: [0, 2], neighborIndices: [0, 1], distances: [-0.0, 0])
        for k in [1, 15, Int.max] {
            let result = try Operations.umapPlacementStart(UMAPPlacementFixtures.rows([[4]]),
                                                           referenceVectors: UMAPPlacementFixtures.rows([[1], [10]]),
                                                           referenceCoordinates: [0, 10], dimensions: 1, graph: graph,
                                                           config: UMAPPlacementConfig(neighbors: k))
            #expect(result.coordinates.map(\.bitPattern) == [Float(5)].map(\.bitPattern))
        }
        #expect(graph.distances.map(\.bitPattern) == [Double(-0.0), 0].map(\.bitPattern))
    }

    @Test func duplicateReferenceVectorsKeepTheirDistinctCoordinates() throws {
        let references = UMAPPlacementFixtures.rows([[1], [1], [5]])
        let coordinates: [Float] = [0, 10, 100]
        let vectorWords = references.map { $0.toArray().map(\.bitPattern) }
        let coordinateWords = coordinates.map(\.bitPattern)
        let result = try Operations.umapPlacementStart(UMAPPlacementFixtures.rows([[2]]), referenceVectors: references,
                                                       referenceCoordinates: coordinates, dimensions: 1,
                                                       config: UMAPPlacementConfig(neighbors: 2))
        #expect(result.coordinates.map(\.bitPattern) == [Float(5)].map(\.bitPattern))
        #expect(coordinates.map(\.bitPattern) == coordinateWords)
        #expect(references.map { $0.toArray().map(\.bitPattern) } == vectorWords)
    }

    @Test func equalCardinalitiesStayInPlacementMode() throws {
        let coordinates: [Float] = [10, 20, 30]
        let result = try Operations.umapPlacementStart(UMAPPlacementFixtures.rows([[1], [9], [3]]),
                                                       referenceVectors: UMAPPlacementFixtures.rows([[1], [2], [3]]),
                                                       referenceCoordinates: coordinates, dimensions: 1,
                                                       config: UMAPPlacementConfig(neighbors: 1))
        #expect(result.coordinates.map(\.bitPattern) == [Float(10), 30, 30].map(\.bitPattern))
        #expect(result.pointCount == 3 && result.dimension == 1)
        #expect(coordinates.map(\.bitPattern) == [Float(10), 20, 30].map(\.bitPattern))
    }

    @Test func wholeInputValidationPrecedesExactMatchesOnSuppliedRoute() throws {
        let graph = try BipartiteKNNGraph(queryCount: 1, referenceCount: 2,
                                         rowOffsets: [0, 1], neighborIndices: [0], distances: [0])
        for invalid: Float in [.nan, .infinity, 0] {
            UMAPPlacementFixtures.errorContains("reference row 1") {
                _ = try Operations.umapPlacementStart(UMAPPlacementFixtures.rows([[1]]),
                                                      referenceVectors: UMAPPlacementFixtures.rows([[1], [invalid]]),
                                                      referenceCoordinates: [7, 8], dimensions: 1, graph: graph,
                                                      config: UMAPPlacementConfig(metric: .cosine))
            }
        }
        UMAPPlacementFixtures.errorContains("coordinate at row 1") {
            _ = try Operations.umapPlacementStart(UMAPPlacementFixtures.rows([[1]]),
                                                  referenceVectors: UMAPPlacementFixtures.rows([[1], [2]]),
                                                  referenceCoordinates: [7, .nan], dimensions: 1, graph: graph)
        }
    }

    @Test func emptyQueriesValidateThenReturnAnEmptyResultWithoutEvents() throws {
        var events: [UMAPPlacementProgress] = []
        let result = try Operations.umapPlacementStart([DynamicVector](), referenceVectors: UMAPPlacementFixtures.rows([[1]]),
                                                       referenceCoordinates: [1, 2, 3], dimensions: 3) { events.append($0) }
        #expect(result.coordinates.isEmpty && result.pointCount == 0 && result.dimension == 3)
        #expect(events.isEmpty)
        #expect(throws: VectorError.self) {
            try Operations.umapPlacementStart([DynamicVector](), referenceVectors: UMAPPlacementFixtures.rows([[1]]),
                                               referenceCoordinates: [1, .infinity], dimensions: 2)
        }
    }

    @Test func graphAndCoordinateShapeValidationPrecedesFiniteElements() throws {
        let graph = try BipartiteKNNGraph(queryCount: 1, referenceCount: 1,
                                         rowOffsets: [0, 1], neighborIndices: [0], distances: [0])
        UMAPPlacementFixtures.errorContains("coordinate count") {
            _ = try Operations.umapPlacementStart(UMAPPlacementFixtures.rows([[1]]),
                                                  referenceVectors: UMAPPlacementFixtures.rows([[.nan]]),
                                                  referenceCoordinates: [], graph: graph)
        }
        UMAPPlacementFixtures.errorContains("counts") {
            _ = try Operations.umapPlacementStart(UMAPPlacementFixtures.rows([[1], [2]]),
                                                  referenceVectors: UMAPPlacementFixtures.rows([[.nan]]),
                                                  referenceCoordinates: [1, 2], graph: graph)
        }
    }
}
