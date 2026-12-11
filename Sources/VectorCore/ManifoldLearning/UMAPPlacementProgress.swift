/// Synchronous progress for new-point starting positions and their exhaustive graph builder.
/// Independent of the four-case fit-stage contract in `UMAPProgress.Stage`.
public struct UMAPPlacementProgress: Sendable, Equatable {
    /// Later releases may add placement stages. Include a `default` in client switches.
    public enum Stage: Sendable, Equatable {
        /// Exact-match index and private distance preparation; one unit.
        case preparation
        /// Exhaustive neighbor construction; completed query rows.
        case graph
        /// Exact copies or membership-weighted starting coordinates; completed query rows.
        case placement
    }

    public let stage: Stage
    public let completed: Int
    public let total: Int

    /// Stores synthetic event values unchanged, without validation or clamping.
    public init(stage: Stage, completed: Int, total: Int) {
        self.stage = stage
        self.completed = completed
        self.total = total
    }
}

internal struct UMAPPlacementExecutionContext {
    let progress: ((UMAPPlacementProgress) -> Void)?

    func checkCancellation() throws {
        try Task.checkCancellation()
    }

    // referenceScanChecksCancellationWithinBlocks exercises cancellation from
    // the traversal closure; referenceScanRetainsOrderAndChecksItsFinalRow covers tails.
    @inline(__always)
    func forEachReference(_ count: Int, body: (Int) throws -> Void) throws {
        try checkCancellation()
        for reference in 0..<count {
            if reference % 256 == 0 { try checkCancellation() }
            try body(reference)
        }
        try checkCancellation()
    }

    // BipartiteKNNGraphTests.progressChecksCancellationBeforeAndAfterHandler
    // cancels in the handler. everyCallbackIncludingFinalCanCancel covers the public routes.
    func report(_ stage: UMAPPlacementProgress.Stage, completed: Int, total: Int) throws {
        try checkCancellation()
        progress?(UMAPPlacementProgress(stage: stage, completed: completed, total: total))
        try checkCancellation()
    }
}
