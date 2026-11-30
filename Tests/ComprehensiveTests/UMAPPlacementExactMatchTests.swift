import Testing
@testable import VectorCore

@Suite
struct UMAPPlacementExactMatchTests {
    @Test(arguments: [KNNGraph.Metric.euclidean, .cosine])
    func lowestGlobalMatchOverridesOmittedOrConflictingNeighbors(metric: KNNGraph.Metric) throws {
        let references = UMAPPlacementFixtures.rows([[1, 2], [7, 8], [1, 2]])
        let coordinates: [Float] = [Float(bitPattern: 0x80000000), 7, 100, 101, 200, 201]
        let graph = try BipartiteKNNGraph(queryCount: 1, referenceCount: 3,
                                         rowOffsets: [0, 1], neighborIndices: [2], distances: [123])
        let choices: [BipartiteKNNGraph?] = [nil, graph]
        for supplied in choices {
            let result = try Operations.umapPlacementStart(UMAPPlacementFixtures.rows([[1, 2]]),
                                                           referenceVectors: references, referenceCoordinates: coordinates,
                                                           graph: supplied, config: UMAPPlacementConfig(neighbors: 1, metric: metric))
            #expect(result.coordinates.map(\.bitPattern) == [UInt32(0x80000000), Float(7).bitPattern])
        }
    }

    @Test func originalSignedZerosCompareByValue() throws {
        let result = try Operations.umapPlacementStart(UMAPPlacementFixtures.rows([[0, 2]]),
                                                       referenceVectors: UMAPPlacementFixtures.rows([[-0.0, 2], [0, 2]]),
                                                       referenceCoordinates: [-0.0, 7, 100, 101])
        #expect(result.coordinates.map(\.bitPattern) == [UInt32(0x80000000), Float(7).bitPattern])
    }

    @Test func candidateVerificationRejectsFingerprintFalsePositives() throws {
        let references: [[Float]] = [[1, 2], [7, 8], [7, 8]]
        // A bucket containing all rows simulates a fingerprint collision. This is
        // the same candidate-verification helper used by the production lookup.
        #expect(try UMAPExactMatchIndex.firstMatch(query: [7, 8], candidates: [0, 1, 2], referenceRows: references) == 1)
        #expect(try UMAPExactMatchIndex.firstMatch(query: [9, 9], candidates: [0, 1, 2], referenceRows: references) == nil)
        let index = try UMAPExactMatchIndex(referenceRows: [[-0.0, 2], [0, 2], [3, 4]])
        #expect(try index.referenceIndex(matching: [0, 2]) == 0)
        #expect(try index.referenceIndex(matching: [3, 4]) == 2)
        #expect(try index.referenceIndex(matching: [2, 0]) == nil)
    }

    @Test func roundedCosineRankingCannotHideAnOriginalMatch() throws {
        let query = UMAPPlacementFixtures.rows([[1, 0]])
        let references = UMAPPlacementFixtures.rows([[2, 0], [1, 0]])
        let graph = try BipartiteKNNGraph.bruteForce(query, referenceVectors: references, neighbors: 1, metric: .cosine)
        #expect(graph.neighborIndices == [0])
        let result = try Operations.umapPlacementStart(query, referenceVectors: references,
                                                       referenceCoordinates: [100, 100, -0.0, 7],
                                                       config: UMAPPlacementConfig(neighbors: 1, metric: .cosine))
        #expect(result.coordinates.map(\.bitPattern) == [UInt32(0x80000000), Float(7).bitPattern])
    }

    @Test func cosineZeroValidationPrecedesAnExactCopy() {
        UMAPPlacementFixtures.errorContains("reference row 0") {
            _ = try Operations.umapPlacementStart(UMAPPlacementFixtures.rows([[0, 0]]),
                                                  referenceVectors: UMAPPlacementFixtures.rows([[0, 0]]),
                                                  referenceCoordinates: [1, 2], config: UMAPPlacementConfig(metric: .cosine))
        }
    }
}
