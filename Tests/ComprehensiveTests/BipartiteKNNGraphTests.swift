import Testing
@testable import VectorCore

@Suite
struct BipartiteKNNGraphTests {
    @Test func separateSidesAllowDiagonalEdges() throws {
        let graph = try BipartiteKNNGraph(queryCount: 2, referenceCount: 2,
                                         rowOffsets: [0, 2, 3], neighborIndices: [0, 1, 1], distances: [0, 2, 0])
        #expect(graph.queryCount == 2 && graph.referenceCount == 2)
        #expect(graph.neighborRange(of: 0) == 0..<2)
        #expect(graph.neighborRange(of: 1) == 2..<3)
        #expect(graph.neighborIndices == [0, 1, 1])
        #expect(graph.edgeCount == 3)
        let unequal = try BipartiteKNNGraph(queryCount: 1, referenceCount: 3,
                                           rowOffsets: [0, 2], neighborIndices: [0, 2], distances: [1, 1])
        #expect(unequal.neighborIndices == [0, 2])
    }

    @Test func emptyQuerySetHasNoRows() throws {
        let graph = try BipartiteKNNGraph(queryCount: 0, referenceCount: 1,
                                         rowOffsets: [0], neighborIndices: [], distances: [])
        #expect(graph.queryCount == 0 && graph.edgeCount == 0)
    }

    @Test func countAndLengthPreflightRejectsUnrepresentableShapes() {
        for (queries, references) in [(-1, 1), (0, 0), (0, Int(Int32.max) + 1), (Int.max, 1)] {
            #expect(throws: VectorError.self) {
                try BipartiteKNNGraph(queryCount: queries, referenceCount: references,
                                      rowOffsets: [0], neighborIndices: [], distances: [])
            }
        }
        for offsets in [[], [0], [1, 1], [0, 2], [0, 1, 1]] {
            #expect(throws: VectorError.self) {
                try BipartiteKNNGraph(queryCount: 1, referenceCount: 1,
                                      rowOffsets: offsets, neighborIndices: [0], distances: [0])
            }
        }
        #expect(throws: VectorError.self) {
            try BipartiteKNNGraph(queryCount: 1, referenceCount: 1,
                                  rowOffsets: [0, 1], neighborIndices: [0], distances: [])
        }
    }

    @Test func everyInteriorOffsetIsCheckedBeforeTraversal() {
        for first in [-1, 0, 1, 2, 3, 4, Int.max] {
            for second in [-1, 0, 1, 2, 3, 4, Int.max] where first != 1 || second != 2 {
                #expect(throws: VectorError.self) {
                    try BipartiteKNNGraph(queryCount: 3, referenceCount: 3,
                                          rowOffsets: [0, first, second, 3],
                                          neighborIndices: [0, 1, 2], distances: [0, 0, 0])
                }
            }
        }
    }

    @Test func emptyRowNamesQuery() {
        do {
            _ = try BipartiteKNNGraph(queryCount: 2, referenceCount: 1,
                                      rowOffsets: [0, 1, 1], neighborIndices: [0], distances: [0])
            Issue.record("Empty query row accepted")
        } catch {
            #expect(String(describing: error).contains("row 1"))
        }
    }

    @Test func invalidIndicesAndDistancesAreRejected() {
        for index: Int32 in [-1, 2] {
            #expect(throws: VectorError.self) {
                try BipartiteKNNGraph(queryCount: 1, referenceCount: 2,
                                      rowOffsets: [0, 1], neighborIndices: [index], distances: [0])
            }
        }
        for distance: Double in [-1, -.leastNonzeroMagnitude, .infinity, -.infinity, .nan] {
            #expect(throws: VectorError.self) {
                try BipartiteKNNGraph(queryCount: 1, referenceCount: 1,
                                      rowOffsets: [0, 1], neighborIndices: [0], distances: [distance])
            }
        }
    }

    @Test func rowsSortByDistanceThenIndexAndDoNotRepeatIDs() {
        let cases: [([Int32], [Double])] = [([0, 1], [2, 1]), ([1, 0], [1, 1]),
                                           ([0, 0], [1, 1]), ([1, 0, 1], [0, 1, 2])]
        for (indices, distances) in cases {
            #expect(throws: VectorError.self) {
                try BipartiteKNNGraph(queryCount: 1, referenceCount: 3,
                                      rowOffsets: [0, indices.count], neighborIndices: indices, distances: distances)
            }
        }
    }

    @Test func validExtremeDistancesAndSignedZerosAreStoredUnchanged() throws {
        let distances: [Double] = [-0.0, 0.0, .leastNonzeroMagnitude, .greatestFiniteMagnitude]
        let graph = try BipartiteKNNGraph(queryCount: 1, referenceCount: 4,
                                         rowOffsets: [0, 4], neighborIndices: [0, 1, 2, 3], distances: distances)
        #expect(graph.distances.map(\.bitPattern) == distances.map(\.bitPattern))
    }

    @Test func progressChecksCancellationBeforeAndAfterHandler() async {
        await Task {
            var calls = 0
            let context = UMAPPlacementExecutionContext(progress: { _ in
                calls += 1
                withUnsafeCurrentTask { $0?.cancel() }
            })
            #expect(throws: CancellationError.self) { try context.report(.preparation, completed: 1, total: 1) }
            #expect(calls == 1)
            #expect(throws: CancellationError.self) { try context.report(.preparation, completed: 1, total: 1) }
            #expect(calls == 1)
            #expect(throws: CancellationError.self) { try UMAPPlacementExecutionContext(progress: nil).checkCancellation() }
        }.value
    }
}
