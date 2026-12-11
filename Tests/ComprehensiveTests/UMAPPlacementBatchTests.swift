import Testing
@testable import VectorCore

@Suite
struct UMAPPlacementBatchTests {
    @Test(arguments: [2, 255, 256, 257, 1_025], [KNNGraph.Metric.euclidean, .cosine])
    func correspondingRowsHaveIdenticalWords(count: Int, metric: KNNGraph.Metric) throws {
        let data = UMAPProgressFixtures.vectors(count: count + 9)
        for target in [data[3], data[8]] {
            try compareBatches(target: target, others: Array(data.suffix(count)),
                               references: Array(data.prefix(8)), metric: metric)
        }
    }

    @Test(arguments: [2, 257], [KNNGraph.Metric.euclidean, .cosine])
    func wideRowsCrossReferenceAndQueryBlocks(count: Int, metric: KNNGraph.Metric) throws {
        var state: UInt32 = 937
        let data = (0..<(257 + 1 + count)).map { _ in
            DynamicVector((0..<768).map { _ -> Float in
                state = state &* 1_664_525 &+ 1_013_904_223
                return Float(Int(state >> 8) - 8_388_608) / 8_388_608
            })
        }
        try compareBatches(target: data[257], others: Array(data.suffix(count)),
                           references: Array(data.prefix(257)), metric: metric)
    }

    private func wideAxis(_ x: Float, _ y: Float) -> DynamicVector {
        DynamicVector([x, y] + Array(repeating: 0, count: 766))
    }

    @Test(arguments: [KNNGraph.Metric.euclidean, .cosine])
    func lastReferenceInTheNextBlockIsTheNearest(metric: KNNGraph.Metric) throws {
        let references = Array(repeating: wideAxis(0, 1), count: 256) + [wideAxis(1, 0)]
        let graph = try BipartiteKNNGraph.bruteForce([wideAxis(2, 0)], referenceVectors: references,
                                                     neighbors: 5, metric: metric)
        #expect(graph.neighborIndices == [256, 0, 1, 2, 3])
    }

    @Test(arguments: [KNNGraph.Metric.euclidean, .cosine])
    func distinctQueryAtTheNextBlockSelectsItsOwnReference(metric: KNNGraph.Metric) throws {
        let references = [wideAxis(1, 0), wideAxis(0, 1)]
        let queries = Array(repeating: wideAxis(2, 0), count: 256) + [wideAxis(0, 2)]
        let expectedIndices: [Int32] = Array(repeating: 0, count: 256) + [1]
        let built = try BipartiteKNNGraph.bruteForce(queries, referenceVectors: references, neighbors: 1, metric: metric)
        #expect(built.neighborIndices == expectedIndices)
        let supplied = try BipartiteKNNGraph(queryCount: queries.count, referenceCount: references.count,
            rowOffsets: Array(0...queries.count), neighborIndices: expectedIndices,
            distances: Array(repeating: metric == .cosine ? 0 : 1, count: queries.count))
        for graph: BipartiteKNNGraph? in [nil, supplied] {
            let placement = try Operations.umapPlacementStart(queries, referenceVectors: references,
                referenceCoordinates: [0, 10], dimensions: 1, graph: graph, config: .init(neighbors: 1, metric: metric))
            #expect(placement.coordinates == Array(repeating: Float(0), count: 256) + [10])
        }
    }

    private func compareBatches(target: DynamicVector, others: [DynamicVector],
                                references: [DynamicVector], metric: KNNGraph.Metric) throws {
        let coordinates = UMAPProgressFixtures.initial(count: references.count, dimensions: 3).flatMap { $0 }
        let config = UMAPPlacementConfig(neighbors: 5, metric: metric)
        func graph(_ queries: [DynamicVector]) throws -> BipartiteKNNGraph {
            try BipartiteKNNGraph.bruteForce(queries, referenceVectors: references, neighbors: 5, metric: metric)
        }
        func words(_ queries: [DynamicVector], supplied: BipartiteKNNGraph? = nil) throws -> [UInt32] {
            try Operations.umapPlacementStart(queries, referenceVectors: references, referenceCoordinates: coordinates,
                dimensions: 3, graph: supplied, config: config).coordinates.map(\.bitPattern)
        }
        let aloneGraph = try graph([target])
        let alone = try words([target])
        let single = try supplied(count: 1, positions: [0], referenceCount: references.count)
        let suppliedAlone = try words([target], supplied: single)
        let count = others.count
        // Both pair orders with the same distinct neighbor, then a duplicate target.
        let groups = count == 2 ? [[0], [1], [0, 1]] : [[0, count / 2, count - 1]]
        for positions in groups {
            var queries = count == 2 ? [others[0], others[0]] : others
            for position in positions { queries[position] = target }
            let batchGraph = try graph(queries)
            let batch = try words(queries)
            let suppliedBatch = try supplied(count: count, positions: Set(positions), referenceCount: references.count)
            let suppliedResult = try words(queries, supplied: suppliedBatch)
            for position in positions {
                let neighbors = batchGraph.neighborRange(of: position)
                let axes = (position * 3)..<(position * 3 + 3)
                #expect(Array(batchGraph.neighborIndices[neighbors]) == aloneGraph.neighborIndices)
                #expect(batchGraph.distances[neighbors].map(\.bitPattern) == aloneGraph.distances.map(\.bitPattern))
                #expect(Array(batch[axes]) == alone)
                #expect(Array(suppliedResult[axes]) == suppliedAlone)
            }
        }
    }

    private func supplied(count: Int, positions: Set<Int>, referenceCount: Int) throws -> BipartiteKNNGraph {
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
        return try BipartiteKNNGraph(queryCount: count, referenceCount: referenceCount, rowOffsets: offsets,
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
