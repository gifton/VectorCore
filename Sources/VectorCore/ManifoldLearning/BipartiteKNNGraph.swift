/// Neighbors from query rows into a separate reference set, in compressed-sparse-row form.
/// A query-to-reference diagonal is legal, including when the two counts are equal.
/// Rows are nonempty, sorted by numerical distance then reference index, with no repeated IDs.
/// Distinct reference IDs may hold duplicate vectors. `BipartiteKNNGraphTests` exercises
/// these invariants, complete offset preflight, and finite Double distance storage.
public struct BipartiteKNNGraph: Sendable {
    public let queryCount: Int
    public let referenceCount: Int
    public let rowOffsets: [Int]
    public let neighborIndices: [Int32]
    public let distances: [Double]
    public var edgeCount: Int { neighborIndices.count }

    /// Validates and stores the graph without recomputing, sorting or pruning distances.
    /// Zero queries use offsets `[0]` and empty entries; the reference remains nonempty.
    /// - Throws: `VectorError` for invalid counts, structure, entries or row ordering.
    ///   An empty row's error identifies its zero-based query index.
    public init(queryCount: Int, referenceCount: Int, rowOffsets: [Int],
                neighborIndices: [Int32], distances: [Double]) throws {
        try self.init(queryCount: queryCount, referenceCount: referenceCount, rowOffsets: rowOffsets,
                      neighborIndices: neighborIndices, distances: distances, execution: nil)
    }

    internal init(queryCount: Int, referenceCount: Int, rowOffsets: [Int],
                  neighborIndices: [Int32], distances: [Double], execution: UMAPPlacementExecutionContext?) throws {
        try execution?.checkCancellation()
        guard queryCount >= 0 else {
            throw VectorError.invalidDimension(queryCount, reason: "queryCount must be nonnegative")
        }
        guard referenceCount >= 1, referenceCount <= Int(Int32.max) else {
            throw VectorError.invalidDimension(referenceCount, reason: "referenceCount must be in 1...Int32.max")
        }
        let offsetCount = try UMAPChecked.increment(queryCount, label: "bipartite offsets")
        _ = try UMAPChecked.count([offsetCount], stride: MemoryLayout<Int>.stride, label: "bipartite offsets")
        guard rowOffsets.count == offsetCount else {
            throw VectorError.invalidData("Bipartite rowOffsets must contain queryCount + 1 entries")
        }
        guard neighborIndices.count == distances.count else {
            throw VectorError.invalidData("Bipartite indices and distances differ in length")
        }
        let edges = neighborIndices.count
        _ = try UMAPChecked.count([edges], stride: MemoryLayout<Double>.stride, label: "bipartite entries")
        guard rowOffsets[0] == 0, rowOffsets[queryCount] == edges else {
            throw VectorError.invalidData("Bipartite offsets must run from zero to the edge count")
        }
        // Check every offset before using any of them to index an entry array.
        // everyInteriorOffsetIsCheckedBeforeTraversal covers the malformed-offset class.
        var previousOffset = 0
        for (position, offset) in rowOffsets.enumerated() {
            if position % 256 == 0 { try execution?.checkCancellation() }
            guard offset >= previousOffset, offset <= edges else {
                throw VectorError.invalidData("Invalid bipartite offset at position \(position)")
            }
            previousOffset = offset
        }
        for query in 0..<queryCount {
            if query % 256 == 0 { try execution?.checkCancellation() }
            let range = rowOffsets[query]..<rowOffsets[query + 1]
            guard !range.isEmpty else {
                throw VectorError.invalidData("Bipartite query row \(query) is empty")
            }
            var seen = Set<Int32>()
            for edge in range {
                let index = neighborIndices[edge]
                let distance = distances[edge]
                guard index >= 0, Int(index) < referenceCount else {
                    throw VectorError.invalidData("Bipartite query row \(query) has invalid reference index \(index)")
                }
                guard distance.isFinite, distance >= 0 else {
                    throw VectorError.invalidData("Bipartite query row \(query) has invalid distance at entry \(edge)")
                }
                guard seen.insert(index).inserted else {
                    throw VectorError.invalidData("Bipartite query row \(query) repeats reference index \(index)")
                }
                if edge > range.lowerBound {
                    let prior = distances[edge - 1]
                    guard prior < distance || (prior == distance && neighborIndices[edge - 1] < index) else {
                        throw VectorError.invalidData("Bipartite query row \(query) is not sorted by distance then index")
                    }
                }
            }
        }
        try execution?.checkCancellation()
        self.queryCount = queryCount
        self.referenceCount = referenceCount
        self.rowOffsets = rowOffsets
        self.neighborIndices = neighborIndices
        self.distances = distances
    }

    /// The stored entry range of one query. The query must be in `0..<queryCount`.
    public func neighborRange(of query: Int) -> Range<Int> {
        precondition(query >= 0 && query < queryCount, "query index out of range")
        return rowOffsets[query]..<rowOffsets[query + 1]
    }
}
