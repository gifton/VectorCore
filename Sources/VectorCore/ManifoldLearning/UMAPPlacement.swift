/// Configuration for the rowLocalMembershipV1 starting-position approximation.
/// Refinement and fit configuration are separate; this operation has no numerical RNG.
public struct UMAPPlacementConfig: Sendable {
    /// Positive neighbor count; used only to build a graph, never to trim supplied rows.
    public var neighbors: Int
    /// Metric for built distances and vector-domain validation on both routes.
    /// Cosine rejects zero vectors even when a graph or exact match is present.
    public var metric: KNNGraph.Metric

    public init(neighbors: Int = 15, metric: KNNGraph.Metric = .euclidean) {
        self.neighbors = neighbors
        self.metric = metric
    }
}

extension Operations {
    /// Initializes new points using rowLocalMembershipV1; this is an approximation,
    /// without layout refinement. Reference and result coordinates are flat point-major arrays.
    ///
    /// After complete input validation, an original-vector exact match copies the
    /// lowest matching reference's Float coordinate words, even when `graph` omits it.
    /// Vector signed zeros compare equal; scalar multiples under cosine do not count
    /// as matches. `UMAPPlacementExactMatchTests` exercises these rules.
    /// Nonmatching supplied rows are authoritative, including their distances and degree
    /// (`UMAPPlacementAuthorityTests`). They are never symmetrized or pruned.
    ///
    /// For other rows, rho is the minimum stored distance, including zero. Memberships
    /// are exp(-max(0, distance-rho)/sigma), and sigma targets log₂(degree+1), with
    /// a row-only mean floor. The weighted coordinate mean uses compensated Double
    /// sums before one finite Float conversion; see `UMAPPlacementCalibrationTests`.
    /// Per-query arithmetic is fixed within one binary, platform and floating-point environment.
    /// `correspondingRowsHaveIdenticalWords` and `wideRowsCrossReferenceAndQueryBlocks` compare batch positions.
    ///
    /// The supplied route validates the original references. A nonempty query batch builds an
    /// exact-match index. Expected work is O((R+Q)D + RL + EL), with up to 66 membership-sum
    /// evaluations per nonmatching row (two endpoints and 64 bisections). Hash collisions can increase lookup work.
    /// Building neighbors additionally costs O(QR(D+K)). Storage stays linear in packed
    /// inputs, edges and result coordinates; no dense Q×R distance matrix is allocated.
    ///
    /// - Throws: Invalid counts, shapes or elements throw `VectorError` (see
    ///   `suppliedGraphReportsInvalidQueryLocation` and `graphAndCoordinateShapeValidationPrecedesFiniteElements`).
    ///   `cosineRejectsNonfiniteDotBeforeClamping` checks `.operationFailed` for a nonfinite dot product.
    ///   The same error is specified for an unmet calibration residual. Exhausting all 64 bisections
    ///   on a valid input is an unverified failure path.
    ///   `entryCancellationPrecedesValidationAndAccess`, `nilHandlerStopsPackingAtTheNextRowBlock`
    ///   and `everyCallbackIncludingFinalCanCancel` exercise `CancellationError` at entry, packing and callback checkpoints.
    ///   `exactEventSequencesAndHandlerIndependence` covers empty calls and synchronous delivery.
    ///   `callbacksAreReleasedWhenEachCallReturns` covers callback lifetime.
    public static func umapPlacementStart<Q: VectorProtocol, R: VectorProtocol>(
        _ queries: [Q], referenceVectors: [R], referenceCoordinates: [Float], dimensions: Int = 2,
        graph: BipartiteKNNGraph? = nil, config: UMAPPlacementConfig = UMAPPlacementConfig(),
        progress: ((UMAPPlacementProgress) -> Void)? = nil
    ) throws -> UMAPResult where Q.Scalar == Float, R.Scalar == Float {
        let execution = UMAPPlacementExecutionContext(progress: progress)
        try execution.checkCancellation()
        let input = try UMAPPlacementInput.validate(queries, references: referenceVectors, neighbors: config.neighbors,
                                                    metric: config.metric, coordinates: referenceCoordinates,
                                                    dimensions: dimensions, graph: graph)
        if queries.isEmpty {
            try execution.checkCancellation()
            return UMAPResult(coordinates: [], pointCount: 0, dimension: dimensions)
        }
        try execution.report(.preparation, completed: 0, total: 1)
        let exactMatches = try UMAPExactMatchIndex(referenceRows: input.referenceRows)
        let selectedGraph: BipartiteKNNGraph
        if let graph {
            selectedGraph = graph
            try execution.report(.preparation, completed: 1, total: 1)
        } else {
            let prepared = try UMAPPlacementDistances(input: input, metric: config.metric)
            try execution.report(.preparation, completed: 1, total: 1)
            selectedGraph = try BipartiteKNNGraph.build(prepared, neighbors: config.neighbors, execution: execution)
        }
        try execution.report(.placement, completed: 0, total: queries.count)
        let count = try UMAPChecked.count([queries.count, dimensions], stride: MemoryLayout<Float>.stride,
                                          label: "placement output")
        var coordinates = [Float](repeating: 0, count: count)
        for query in input.queryRows.indices {
            if query % 256 == 0 { try execution.checkCancellation() }
            let destination = query * dimensions
            if let reference = try exactMatches.referenceIndex(matching: input.queryRows[query]) {
                let source = reference * dimensions
                for axis in 0..<dimensions { coordinates[destination + axis] = referenceCoordinates[source + axis] }
            } else {
                let range = selectedGraph.neighborRange(of: query)
                let row = try UMAPPlacementCalibration.calibrate(selectedGraph.distances[range], query: query)
                let values = try UMAPPlacementCalibration.weightedCoordinates(
                    indices: selectedGraph.neighborIndices[range], weights: row.memberships,
                    referenceCoordinates: referenceCoordinates, dimensions: dimensions, query: query)
                for axis in 0..<dimensions { coordinates[destination + axis] = values[axis] }
            }
            let completed = query + 1
            if completed % 256 == 0 {
                try execution.checkCancellation()
                if completed < queries.count { try execution.report(.placement, completed: completed, total: queries.count) }
            }
        }
        try execution.report(.placement, completed: queries.count, total: queries.count)
        return UMAPResult(coordinates: coordinates, pointCount: queries.count, dimension: dimensions)
    }
}
