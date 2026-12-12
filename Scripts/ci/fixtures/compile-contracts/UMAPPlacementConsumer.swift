import Foundation
import VectorCore

precondition(withUnsafeCurrentTask { $0 == nil })
let references = try [Vector2([1, 0]), Vector2([0, 1]), Vector2([1, 0])]
let queries = [DynamicVector([1, 0]), DynamicVector([3, 0])]
let coordinates: [Float] = [-0.0, 7, 10, 10, 90, 90]
let graph = try BipartiteKNNGraph.bruteForce(queries, referenceVectors: references, neighbors: 2)
precondition(graph.queryCount == 2 && graph.referenceCount == 3 && graph.edgeCount == 4)
precondition(graph.neighborRange(of: 1) == 2..<4)
let defaultResult: UMAPResult = try Operations.umapPlacementStart(queries, referenceVectors: references,
    referenceCoordinates: coordinates)
precondition(defaultResult.pointCount == 2 && defaultResult.dimension == 2)
precondition(defaultResult.coordinates.prefix(2).map(\.bitPattern) == coordinates.prefix(2).map(\.bitPattern))

// ANN distances may be widened from Float. The caller owns their metric/units.
let annDistances: [Float] = [123, 0, 0]
let supplied = try BipartiteKNNGraph(queryCount: 2, referenceCount: 3, rowOffsets: [0, 1, 3],
    neighborIndices: [2, 0, 1], distances: annDistances.map(Double.init))
var events: [UMAPPlacementProgress] = []
let caller = Thread.current
let result = try Operations.umapPlacementStart(queries, referenceVectors: references,
    referenceCoordinates: coordinates, dimensions: 2, graph: supplied, config: .init(neighbors: 1, metric: .cosine)) {
    precondition(Thread.current === caller)
    events.append($0)
}
precondition(result.coordinates.prefix(2).map(\.bitPattern) == coordinates.prefix(2).map(\.bitPattern))
precondition(result.coordinates.suffix(2).map(\.bitPattern) == [Float(5), Float(8.5)].map(\.bitPattern))
precondition(events.filter { $0.completed == 0 }.map(\.stage) == [.preparation, .placement])
let builtCosine = try BipartiteKNNGraph.bruteForce(queries, referenceVectors: references, neighbors: 1, metric: .cosine)
precondition(builtCosine.neighborIndices == [0, 0])

func requireSendable<T: Sendable>(_ value: T) {}
requireSendable(graph)
requireSendable(UMAPPlacementConfig())
let rawProgress = UMAPPlacementProgress(stage: .placement, completed: -3, total: 0)
requireSendable(rawProgress)
requireSendable(rawProgress.stage)
precondition(rawProgress.completed == -3 && rawProgress.total == 0)
func placementStage(_ stage: UMAPPlacementProgress.Stage) -> Int {
    switch stage {
    case .preparation: 0
    case .graph: 1
    case .placement: 2
    default: -1
    }
}
// The existing fit enum remains closed and source compatible.
func fitStage(_ stage: UMAPProgress.Stage) -> Int {
    switch stage {
    case .graph: 0
    case .initialization: 1
    case .fuzzySet: 2
    case .layout: 3
    }
}
precondition(placementStage(rawProgress.stage) == 2 && fitStage(.layout) == 3)
print("UMAP_PLACEMENT_OK")
