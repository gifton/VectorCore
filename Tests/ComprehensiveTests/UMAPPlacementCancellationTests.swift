import Testing
@testable import VectorCore

@Suite
struct UMAPPlacementCancellationTests {
    private func invoke(_ route: PlacementLifecycle.Route, values: [PlacementAccessVector],
                        references: [PlacementAccessVector], neighbors: Int,
                        progress: ((UMAPPlacementProgress) -> Void)? = nil) throws {
        switch route {
        case .standalone:
            _ = try BipartiteKNNGraph.bruteForce(values, referenceVectors: references, neighbors: neighbors, progress: progress)
        case .built, .supplied:
            let graph = route == .supplied ? try PlacementLifecycle.graph(queries: values.count, references: references.count) : nil
            _ = try Operations.umapPlacementStart(values, referenceVectors: references,
                referenceCoordinates: Array(repeating: 0, count: references.count * 2), graph: graph,
                config: .init(neighbors: neighbors), progress: progress)
        }
    }

    @Test(arguments: PlacementLifecycle.Route.allCases, [false, true])
    func entryCancellationPrecedesValidationAndAccess(route: PlacementLifecycle.Route, handler: Bool) async {
        let witness = PlacementAccessWitness()
        let values = [PlacementAccessVector([.nan], witness: witness)]
        await Task {
            withUnsafeCurrentTask { $0?.cancel() }
            var events: [UMAPPlacementProgress] = []
            #expect(throws: CancellationError.self) {
                try invoke(route, values: values, references: values, neighbors: 0,
                           progress: handler ? { events.append($0) } : nil)
            }
            #expect(events.isEmpty)
        }.value
        #expect(witness.snapshot.isEmpty)
    }

    @Test(arguments: PlacementLifecycle.Route.allCases)
    func everyCallbackIncludingFinalCanCancel(route: PlacementLifecycle.Route) async throws {
        let control = PlacementLifecycle.events(route, count: 513)
        for stop in control.indices {
            await Task {
                var events: [UMAPPlacementProgress] = []
                #expect(throws: CancellationError.self) {
                    _ = try PlacementLifecycle.run(route, count: 513) {
                        events.append($0)
                        if events.count == stop + 1 { withUnsafeCurrentTask { $0?.cancel() } }
                    }
                }
                #expect(events == Array(control.prefix(stop + 1)))
            }.value
        }
    }

    @Test(arguments: PlacementLifecycle.Route.allCases)
    func nilHandlerStopsPackingAtTheNextRowBlock(route: PlacementLifecycle.Route) async {
        let witness = PlacementAccessWitness(cancelOnBorrow: true)
        let references = (0..<513).map { PlacementAccessVector([Float($0 + 1)], witness: witness) }
        let query = [PlacementAccessVector([700], witness: witness)]
        await Task {
            #expect(throws: CancellationError.self) {
                try invoke(route, values: query, references: references, neighbors: 1)
            }
        }.value
        // The first borrowed row cancels. Finishing the whole 513-row pass would
        // violate the checkpoint contract; row 256 must never be borrowed.
        #expect(witness.snapshot["borrow"] == 256)
        #expect(witness.snapshot["array"] == nil)
        #expect(witness.snapshot["mutable"] == nil)
    }
}
