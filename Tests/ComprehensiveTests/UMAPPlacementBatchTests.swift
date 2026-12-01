import Testing
@testable import VectorCore

@Suite
struct UMAPPlacementBatchTests {
    @Test(arguments: [1, 2, 255, 256, 257, 1_025], [KNNGraph.Metric.euclidean, .cosine])
    func correspondingRowsHaveIdenticalWords(count: Int, metric: KNNGraph.Metric) throws {
        let data = UMAPProgressFixtures.vectors(count: count + 9)
        let references = Array(data.prefix(8))
        let coordinates = UMAPProgressFixtures.initial(count: 8, dimensions: 3).flatMap { $0 }
        let config = UMAPPlacementConfig(neighbors: 5, metric: metric)
        for exact in [false, true] {
            let target = data[exact ? 3 : 8]
            var queries = Array(data.suffix(count))
            let positions = Set([0, count / 2, count - 1]).sorted()
            for position in positions { queries[position] = target }
            let aloneGraph = try BipartiteKNNGraph.bruteForce([target], referenceVectors: references,
                                                             neighbors: 5, metric: metric)
            let batchGraph = try BipartiteKNNGraph.bruteForce(queries, referenceVectors: references,
                                                             neighbors: 5, metric: metric)
            let alone = try Operations.umapPlacementStart([target], referenceVectors: references,
                referenceCoordinates: coordinates, dimensions: 3, config: config).coordinates.map(\.bitPattern)
            let batch = try Operations.umapPlacementStart(queries, referenceVectors: references,
                referenceCoordinates: coordinates, dimensions: 3, config: config).coordinates.map(\.bitPattern)
            for position in positions {
                let range = batchGraph.neighborRange(of: position)
                #expect(Array(batchGraph.neighborIndices[range]) == aloneGraph.neighborIndices)
                #expect(batchGraph.distances[range].map(\.bitPattern) == aloneGraph.distances.map(\.bitPattern))
                #expect(Array(batch[(position * 3)..<(position * 3 + 3)]) == alone)
            }

            // Other queries have radically different degrees/scales. Their rows cannot
            // change the target's bandwidth floor or reduction order.
            let single = try supplied(count: 1, positions: [0])
            let suppliedBatch = try supplied(count: count, positions: Set(positions))
            let suppliedAlone = try Operations.umapPlacementStart([target], referenceVectors: references,
                referenceCoordinates: coordinates, dimensions: 3, graph: single, config: config)
                .coordinates.map(\.bitPattern)
            let suppliedResult = try Operations.umapPlacementStart(queries, referenceVectors: references,
                referenceCoordinates: coordinates, dimensions: 3, graph: suppliedBatch, config: config)
                .coordinates.map(\.bitPattern)
            for position in positions {
                #expect(Array(suppliedResult[(position * 3)..<(position * 3 + 3)]) == suppliedAlone)
            }
        }
    }

    private func supplied(count: Int, positions: Set<Int>) throws -> BipartiteKNNGraph {
        var offsets = [0]
        var indices: [Int32] = []
        var distances: [Double] = []
        for query in 0..<count {
            if positions.contains(query) {
                indices += [0, 2]
                distances += [0.5, 4]
            } else {
                indices += [1, 4, 7]
                distances += [0, .leastNonzeroMagnitude, .greatestFiniteMagnitude]
            }
            offsets.append(indices.count)
        }
        return try BipartiteKNNGraph(queryCount: count, referenceCount: 8, rowOffsets: offsets,
                                     neighborIndices: indices, distances: distances)
    }

    @Test(arguments: [1, 2, 255, 256, 257, 1_025])
    func roundedCosineZeroDoesNotChangeExactCopies(count: Int) throws {
        let references = UMAPPlacementFixtures.rows([[2, 0], [1, 0], [0, 1]])
        let query = DynamicVector([1, 0])
        let result = try Operations.umapPlacementStart(Array(repeating: query, count: count), referenceVectors: references,
            referenceCoordinates: [100, 100, -0.0, 7, 10, 10], config: .init(neighbors: 1, metric: .cosine))
        let expected: [UInt32] = [Float(-0.0).bitPattern, Float(7).bitPattern]
        for position in 0..<count {
            #expect(result.coordinates[(position * 2)..<(position * 2 + 2)].map(\.bitPattern) == expected)
        }
    }
}
