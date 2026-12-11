import Foundation
import Testing
@testable import VectorCore

enum PlacementLifecycle {
    enum Route: CaseIterable, Sendable {
        case built, supplied, standalone
        var stages: [UMAPPlacementProgress.Stage] {
            switch self {
            case .built: [.preparation, .graph, .placement]
            case .supplied: [.preparation, .placement]
            case .standalone: [.preparation, .graph]
            }
        }
    }

    static func graph(queries: Int, references: Int = 2) throws -> BipartiteKNNGraph {
        try BipartiteKNNGraph(queryCount: queries, referenceCount: references, rowOffsets: Array(0...queries),
            neighborIndices: Array(repeating: 0, count: queries), distances: Array(repeating: 1, count: queries))
    }

    static func run(_ route: Route, count: Int, progress: ((UMAPPlacementProgress) -> Void)? = nil) throws -> [UInt64] {
        let references = UMAPPlacementFixtures.rows([[1], [3]])
        let queries = Array(repeating: DynamicVector([2]), count: count)
        switch route {
        case .standalone:
            return try BipartiteKNNGraph.bruteForce(queries, referenceVectors: references, neighbors: 2, progress: progress)
                .distances.map(\.bitPattern)
        case .built, .supplied:
            let selected = route == .supplied ? try graph(queries: count) : nil
            return try Operations.umapPlacementStart(queries, referenceVectors: references,
                referenceCoordinates: [-0.0, 7, 10, 20], graph: selected, config: .init(neighbors: 2), progress: progress)
                .coordinates.map { UInt64($0.bitPattern) }
        }
    }

    static func events(_ route: Route, count: Int) -> [UMAPPlacementProgress] {
        guard count > 0 else { return [] }
        return route.stages.flatMap { stage in
            let total = stage == .preparation ? 1 : count
            let completed = [0] + Array(stride(from: 256, to: total, by: 256)) + [total]
            return completed.map { UMAPPlacementProgress(stage: stage, completed: $0, total: total) }
        }
    }
}

@Suite
struct UMAPPlacementProgressTests {
    @Test(arguments: PlacementLifecycle.Route.allCases, [0, 1, 256, 257, 513])
    func exactEventSequencesAndHandlerIndependence(route: PlacementLifecycle.Route, count: Int) throws {
        let caller = Thread.current
        var events: [UMAPPlacementProgress] = []
        let observed = try PlacementLifecycle.run(route, count: count) {
            #expect(Thread.current === caller)
            events.append($0)
        }
        #expect(events == PlacementLifecycle.events(route, count: count))
        let withoutHandler = try PlacementLifecycle.run(route, count: count)
        #expect(observed == withoutHandler)
    }

    @Test func validationPrecedesAllCallbacks() throws {
        for supplied in [false, true] {
            var events: [UMAPPlacementProgress] = []
            #expect(throws: VectorError.self) {
                _ = try Operations.umapPlacementStart(UMAPPlacementFixtures.rows([[1]]),
                    referenceVectors: UMAPPlacementFixtures.rows([[.nan], [2]]), referenceCoordinates: [0, 1, 2, 3],
                    graph: supplied ? PlacementLifecycle.graph(queries: 1) : nil) { events.append($0) }
            }
            #expect(events.isEmpty)
        }
        var events: [UMAPPlacementProgress] = []
        #expect(throws: VectorError.self) {
            _ = try BipartiteKNNGraph.bruteForce(UMAPPlacementFixtures.rows([[1]]),
                referenceVectors: UMAPPlacementFixtures.rows([[.nan]]), neighbors: 1) { events.append($0) }
        }
        #expect(events.isEmpty)
    }

    @Test func callbacksAreReleasedWhenEachCallReturns() throws {
        final class Capture {}
        for route in PlacementLifecycle.Route.allCases {
            weak var released: Capture?
            do {
                let capture = Capture()
                released = capture
                _ = try PlacementLifecycle.run(route, count: 1) { _ in withExtendedLifetime(capture) {} }
            }
            #expect(released == nil)
        }
    }
}
