extension BipartiteKNNGraph {
    /// Exhaustive query-to-reference neighbors for sample-scale placement.
    /// Distances use fixed component-order compensated Double reductions: direct
    /// Euclidean differences, or privately Double-normalized cosine in `[0, 2]`.
    /// `BipartiteKNNBuilderTests` and `UMAPPlacementRangeTests` cover ordering,
    /// generic buffers, metric examples and finite Float extremes.
    ///
    /// Rows contain `min(neighbors, referenceCount)` entries, ordered by the stored
    /// Double distance then index. Unlike the one-sided graph, diagonal edges are legal.
    /// Work is O(Q R (D + K)), storage O((Q + R)D + QK), with no dense Q×R panel.
    /// - Throws: Invalid input throws `VectorError` (see `preflightValidatesEmptyQueriesAndUnusedReferences`).
    ///   `entryCancellationPrecedesValidationAndAccess` and `everyCallbackIncludingFinalCanCancel` exercise
    ///   `CancellationError` on entry and around callbacks. `builderProgressAndEmptyQueries` covers empty queries,
    ///   `exactEventSequencesAndHandlerIndependence` checks delivery on the calling thread and
    ///   `callbacksAreReleasedWhenEachCallReturns` checks callback lifetime.
    public static func bruteForce<Q: VectorProtocol, R: VectorProtocol>(
        _ queries: [Q], referenceVectors: [R], neighbors: Int, metric: KNNGraph.Metric = .euclidean,
        progress: ((UMAPPlacementProgress) -> Void)? = nil
    ) throws -> BipartiteKNNGraph where Q.Scalar == Float, R.Scalar == Float {
        let execution = UMAPPlacementExecutionContext(progress: progress)
        try execution.checkCancellation()
        let input = try UMAPPlacementInput.validate(queries, references: referenceVectors, neighbors: neighbors, metric: metric)
        if queries.isEmpty {
            try execution.checkCancellation()
            return try BipartiteKNNGraph(queryCount: 0, referenceCount: referenceVectors.count,
                                         rowOffsets: [0], neighborIndices: [], distances: [])
        }
        try execution.report(.preparation, completed: 0, total: 1)
        let prepared = try UMAPPlacementDistances(input: input, metric: metric)
        try execution.report(.preparation, completed: 1, total: 1)
        return try build(prepared, neighbors: neighbors, execution: execution)
    }

    internal static func build(_ prepared: UMAPPlacementDistances, neighbors: Int,
                               execution: UMAPPlacementExecutionContext) throws -> BipartiteKNNGraph {
        let queries = prepared.queries.count, references = prepared.references.count
        let sizes = try UMAPPlacementInput.checkedSizes(queries: queries, references: references,
                                                       dimension: prepared.dimension, neighbors: neighbors)
        try execution.report(.graph, completed: 0, total: queries)
        var indices: [Int32] = [], distances: [Double] = []
        indices.reserveCapacity(sizes.edges)
        distances.reserveCapacity(sizes.edges)
        var bestDistances = [Double](repeating: .infinity, count: sizes.degree)
        var bestIndices = [Int32](repeating: -1, count: sizes.degree)
        for query in 0..<queries {
            if query % 256 == 0 { try execution.checkCancellation() }
            for rank in 0..<sizes.degree { bestDistances[rank] = .infinity; bestIndices[rank] = -1 }
            try execution.forEachReference(references) { reference in
                let distance = try prepared.distance(query: query, reference: reference)
                // References are visited in increasing index order, so an equal
                // distance cannot displace an earlier index at the cutoff.
                if distance >= bestDistances[sizes.degree - 1] { return }
                var position = sizes.degree - 1
                while position > 0 && bestDistances[position - 1] > distance {
                    bestDistances[position] = bestDistances[position - 1]
                    bestIndices[position] = bestIndices[position - 1]
                    position -= 1
                }
                bestDistances[position] = distance
                bestIndices[position] = Int32(reference)
            }
            indices.append(contentsOf: bestIndices)
            distances.append(contentsOf: bestDistances)
            let completed = query + 1
            if completed % 256 == 0 {
                try execution.checkCancellation()
                if completed < queries { try execution.report(.graph, completed: completed, total: queries) }
            }
        }
        try execution.checkCancellation()
        var offsets = [Int](repeating: 0, count: sizes.offsets)
        for row in offsets.indices {
            if row % 256 == 0 { try execution.checkCancellation() }
            offsets[row] = row * sizes.degree // Bounded by checked queries * degree.
        }
        let result = try BipartiteKNNGraph(queryCount: queries, referenceCount: references, rowOffsets: offsets,
                                          neighborIndices: indices, distances: distances, execution: execution)
        try execution.report(.graph, completed: queries, total: queries)
        return result
    }
}

internal struct UMAPPlacementDistances {
    let references: [[Double]]
    let queries: [[Double]]
    let dimension: Int
    let metric: KNNGraph.Metric

    init(input: UMAPPlacementInput, metric: KNNGraph.Metric) throws {
        self.metric = metric
        dimension = input.dimension
        references = try Self.prepare(input.referenceRows, metric: metric)
        queries = try Self.prepare(input.queryRows, metric: metric)
    }

    private static func prepare(_ rows: [[Float]], metric: KNNGraph.Metric) throws -> [[Double]] {
        var result: [[Double]] = []
        result.reserveCapacity(rows.count)
        for row in rows.indices {
            if row % 256 == 0 { try Task.checkCancellation() }
            var values = rows[row].map(Double.init)
            if metric == .cosine {
                var squares = UMAPPlacementSum()
                for value in values { squares.add(value * value) }
                let norm = squares.value.squareRoot()
                guard norm.isFinite, norm > 0 else { throw UMAPChecked.failure("placement cosine norm") }
                for component in values.indices { values[component] /= norm }
            }
            result.append(values)
        }
        try Task.checkCancellation()
        return result
    }

    func distance(query: Int, reference: Int) throws -> Double {
        let q = queries[query], r = references[reference]
        var sum = UMAPPlacementSum()
        switch metric {
        case .euclidean:
            for component in 0..<dimension {
                let difference = q[component] - r[component]
                sum.add(difference * difference)
            }
            let distance = sum.value.squareRoot()
            guard distance.isFinite else { throw UMAPChecked.failure("placement Euclidean query \(query), reference \(reference)") }
            return distance
        case .cosine:
            for component in 0..<dimension { sum.add(q[component] * r[component]) }
            return try Self.cosineDistance(dot: sum.value, query: query, reference: reference)
        }
    }

    static func cosineDistance(dot: Double, query: Int, reference: Int) throws -> Double {
        guard dot.isFinite else { throw UMAPChecked.failure("placement cosine query \(query), reference \(reference)") }
        return min(2, max(0, 1 - dot))
    }
}
