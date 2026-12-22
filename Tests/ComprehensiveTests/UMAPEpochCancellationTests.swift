import Testing
@testable import VectorCore

@Suite
struct UMAPEpochCancellationTests {
    // Repeated maximum-weight edges make the first due epoch and its draw counts explicit.
    private func optimize(_ coordinates: inout [Float], edges count: Int, rate: Int, execution: UMAPExecutionContext?) throws {
        let edges = UMAPEdgeList(heads: Array(repeating: 0, count: count),
                                 tails: Array(repeating: 1, count: count),
                                 weights: Array(repeating: 1, count: count))
        try UMAPLayout.optimize(edges: edges, coordinates: &coordinates, pointCount: 2, dimension: 1,
                                parameters: .init(a: 1, b: 1, epochs: 2, learningRate: 1, negativeSampleRate: rate, seed: 19),
                                execution: execution)
    }

    @Test func largeScheduleArithmeticOnly() throws {
        // Never run this layout. At epoch 1 the maximum-weight edge has cadence 1.
        let rate = 1 << min(51, Int.bitWidth - 3)
        try UMAPConfig(epochs: 2, negativeSampleRate: rate).validate()
        try UMAPChecked.schedule(epochs: 2, negativeRate: rate)
        let interval = 1 / Double(rate)
        #expect(try UMAPChecked.dueCount((1 - interval) / interval) == rate - 1)
    }

    @Test func skippedEdgesCanCancelBeforeFirstReport() async {
        await Task {
            var coordinates: [Float] = [0, 1]
            var events: [UMAPProgress] = []
            var checks = 0
            let execution = UMAPExecutionContext(progress: { events.append($0) }, beforeEpochCheckpoint: {
                checks += 1
                if checks == 2 { withUnsafeCurrentTask { $0?.cancel() } }
            })
            #expect(throws: CancellationError.self) {
                try optimize(&coordinates, edges: 769, rate: 0, execution: execution)
            }
            #expect(checks == 2)
            #expect(events.isEmpty)
            #expect(coordinates.map(\.bitPattern) == [Float(0).bitPattern, Float(1).bitPattern])
        }.value
    }

    @Test(arguments: [false, true])
    func cancellationInsideOneNegativeRun(handler: Bool) async throws {
        // The second checkpoint follows one scan and 511 draws, including self picks.
        // With a rate of 512 the same edge finishes exactly that prefix in epoch 1.
        var prefix: [Float] = [0, 1]
        try optimize(&prefix, edges: 1, rate: 512, execution: nil)
        var full: [Float] = [0, 1]
        try optimize(&full, edges: 1, rate: 1024, execution: nil)
        let expected = prefix.map(\.bitPattern)
        #expect(full.map(\.bitPattern) != expected)

        await Task {
            var coordinates: [Float] = [0, 1]
            var events: [UMAPProgress] = []
            var checks = 0
            let execution = UMAPExecutionContext(progress: handler ? { events.append($0) } : nil, beforeEpochCheckpoint: {
                checks += 1
                if checks == 2 { withUnsafeCurrentTask { $0?.cancel() } }
            })
            #expect(throws: CancellationError.self) {
                try optimize(&coordinates, edges: 1, rate: 1024, execution: execution)
            }
            #expect(checks == 2)
            #expect(events == (handler ? [UMAPProgress(stage: .layout, completed: 1, total: 2)] : []))
            #expect(coordinates.map(\.bitPattern) == expected)
        }.value
    }

    @Test(arguments: [(255, 0), (256, 0), (257, 0), (513, 1), (129, 2), (513, 5), (15, 128),
                      (1, 255), (1, 256), (1, 257), (1, 258), (1, 513)])
    func scansAndDrawsShareEachEpochBudget(edges: Int, rate: Int) throws {
        var coordinates: [Float] = [0, 1]
        var checks = 0
        var checksPerEpoch: [Int] = []
        let execution = UMAPExecutionContext(progress: { _ in
            checksPerEpoch.append(checks)
            checks = 0
        }, beforeEpochCheckpoint: { checks += 1 })
        try optimize(&coordinates, edges: edges, rate: rate, execution: execution)
        // Epoch 0 only scans. In epoch 1 each edge costs a scan plus max(0, rate - 1) draws
        // for the rates here. An exact final block uses the report's existing check.
        let work = edges * max(1, rate)
        #expect(checksPerEpoch == [(edges - 1) / 256, (work - 1) / 256])
    }

    @Test(arguments: [(129, 5), (4, 1024)])
    func publicFitsKeepProgressAndCoordinates(points: Int, rate: Int) throws {
        let graph = try UMAPProgressFixtures.ring(count: points)
        let values = UMAPProgressFixtures.vectors(count: points)
        let config = UMAPConfig(epochs: 2, negativeSampleRate: rate, initialization: .random, seed: 19)
        let plain = try Operations.umap(graph: graph, config: config)
        let vector = try Operations.umap(values, graph: graph, config: config, progress: nil)
        var events: [UMAPProgress] = []
        let observed = try Operations.umap(values, graph: graph, config: config) { events.append($0) }
        var graphEvents: [UMAPProgress] = []
        let graphFit = try Operations.umap(graph: graph, config: config) { graphEvents.append($0) }
        for result in [vector, observed, graphFit] {
            #expect(result.coordinates.map(\.bitPattern) == plain.coordinates.map(\.bitPattern))
        }
        #expect(graphEvents == events)
        #expect(events.filter { $0.stage == .layout } == (0...2).map { UMAPProgress(stage: .layout, completed: $0, total: 2) })
    }
}
