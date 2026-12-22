import Foundation
import Testing
@testable import VectorCore

@Suite
struct UMAPPlacementInterpolationTests {
    // A query outside the reference set always takes the interpolation route.
    private func supplied(_ distances: [Double], coordinates: [Float]) throws -> Double {
        let indices = coordinates.indices.map(Int32.init)
        let graph = try BipartiteKNNGraph(queryCount: 1, referenceCount: indices.count,
            rowOffsets: [0, indices.count], neighborIndices: indices, distances: distances)
        let result = try Operations.umapPlacementStart([DynamicVector([-1])],
            referenceVectors: coordinates.indices.map { DynamicVector([Float($0)]) },
            referenceCoordinates: coordinates, dimensions: 1, graph: graph)
        return Double(result.coordinates[0])
    }

    @Test func oneFloatStepSwitchesFromCopyToQuarterWeight() throws {
        let references = (1...15).map { DynamicVector([Float($0)]) }
        let queries = UMAPPlacementFixtures.rows([[1], [Float(1).nextUp]])
        // Only the nearest reference contributes to the numerator, exposing its normalized weight.
        let coordinates: [Float] = [1] + Array(repeating: 0, count: 14)
        let graph = try BipartiteKNNGraph.bruteForce(queries, referenceVectors: references, neighbors: 20)
        let range = graph.neighborRange(of: 1)
        try #require(range.count == 15)
        #expect(graph.neighborIndices[range.lowerBound] == 0)
        let distances = graph.distances[range]
        let row = try UMAPPlacementCalibration.calibrate(distances, query: 1)
        let floor = 1e-3 * distances.reduce(0, +) / 15
        #expect(exp(row.preFloorLogBandwidth) > floor)
        try #require(row.memberships.count == range.count)
        #expect(abs(row.memberships[0] - 1) < 1e-12)
        let sum = row.memberships.reduce(0, +)
        #expect(abs(sum - 4) <= 4e-5)

        // log₂(15 + 1) = 4. The sum tolerance allows about 2.5e-6 error in its reciprocal.
        let routes: [(BipartiteKNNGraph?, Int)] = [(nil, 20), (graph, 1)]
        for (supplied, neighbors) in routes {
            let result = try Operations.umapPlacementStart(queries, referenceVectors: references,
                referenceCoordinates: coordinates, dimensions: 1, graph: supplied, config: .init(neighbors: neighbors))
            try #require(result.coordinates.count == 2)
            #expect(result.coordinates[0].bitPattern == coordinates[0].bitPattern)
            #expect(abs(Double(result.coordinates[1]) - 0.25) < 3e-6)
        }
    }

    @Test func parallelCosineQueriesAgreeAcrossRoundedZero() throws {
        let axes: [[Float]] = [[1, 2, 3], [1, 1, 7]]
        let positions = try axes.map { axis in
            let start = try Operations.umapPlacementStart([DynamicVector(axis.map { 2 * $0 })],
                referenceVectors: UMAPPlacementFixtures.rows([axis, [3, 1, 0]]),
                referenceCoordinates: [0, 10], dimensions: 1, config: .init(neighbors: 2, metric: .cosine))
            return Double(start.coordinates[0])
        }
        // For degree two the second weight is log₂(3) − 1.
        let expected = 10 * (1 - 1 / log2(3.0))
        #expect(abs(positions[0] - positions[1]) < 1e-4)
        for position in positions { #expect(abs(position - expected) < 1e-4) }
    }

    @Test func parallelCosineDirectionsInterpolateFromTheirStoredDistanceWords() throws {
        let references = UMAPPlacementFixtures.rows([[1, 1], [3, 3]])
        let queries = UMAPPlacementFixtures.rows([[2, 2], [6, 6]])
        let config = UMAPPlacementConfig(neighbors: 2, metric: .cosine)
        func place(_ graph: BipartiteKNNGraph?) throws -> [Float] {
            try Operations.umapPlacementStart(queries, referenceVectors: references, referenceCoordinates: [0, 10],
                                              dimensions: 1, graph: graph, config: config).coordinates
        }
        let graph = try BipartiteKNNGraph.bruteForce(queries, referenceVectors: references, neighbors: 2, metric: .cosine)
        let built = try place(nil)
        let replay = try place(graph)
        #expect(built.map(\.bitPattern) == replay.map(\.bitPattern))

        let target = log2(3.0)
        for (row, scale) in [2.0, 6.0].enumerated() {
            // Each vector has two equal components, so its dot product sums two identical rounded products.
            let queryUnit = scale / sqrt(2 * scale * scale)
            let distances = [1.0, 3.0].map { reference -> Double in
                let referenceUnit = reference / sqrt(2 * reference * reference)
                let term = queryUnit * referenceUnit
                return min(2, max(0, 1 - (term + term)))
            }
            let indexed = graph.neighborRange(of: row).sorted { graph.neighborIndices[$0] < graph.neighborIndices[$1] }
            #expect(indexed.map { graph.neighborIndices[$0] } == [0, 1])
            #expect(indexed.map { graph.distances[$0].bitPattern } == distances.map(\.bitPattern))

            let delta = abs(distances[0] - distances[1])
            var expected = 5.0
            if delta > 0 {
                let solved = -delta / log(target - 1)
                let floor = 1e-3 * (distances[0] + distances[1]) / 2
                let weaker = exp(-delta / max(solved, floor))
                expected = (distances[0] < distances[1] ? 10 * weaker : 10) / (1 + weaker)
            }
            #expect(abs(Double(built[row]) - expected) < 1e-4)
        }

        // Supply the reference-host distance words even if another toolchain rounds the built graph differently.
        let measured = try BipartiteKNNGraph(queryCount: 2, referenceCount: 2, rowOffsets: [0, 2, 4],
                                             neighborIndices: [1, 0, 0, 1], distances: [0, 0x1p-52, 0, 0])
        let positions = try place(measured)
        #expect(abs(Double(positions[0]) - 10 / target) < 1e-4)
        #expect(positions[1].bitPattern == Float(5).bitPattern)
    }

    @Test func zeroDistanceParticipatesInRowMinimum() throws {
        // With rho = 0 the positive weights are x and x⁸. Newton's method
        // solves x + x⁸ = 1 independently of the library's bandwidth bracket.
        var x = 0.8
        for _ in 0..<8 { x -= (x + pow(x, 8) - 1) / (1 + 8 * pow(x, 7)) }
        let expected = (10 * x + 20 * pow(x, 8)) / 2
        let position = try supplied([0, 0.5, 4], coordinates: [0, 10, 20])
        #expect(abs(position - expected) < 1e-4)
    }

    @Test func calibratedWeightsReachTheCoordinate() throws {
        let target = log2(3.0)
        let expected = 10 * (target - 1) / target
        let position = try supplied([0.5, 4], coordinates: [0, 10])
        #expect(abs(position - expected) < 1e-4)
    }

    @Test func rowMeanFloorChangesTheCoordinate() throws {
        // Three zero deltas already exceed log₂(5), leaving only the mean floor.
        let last = 1.0005
        let floor = 1e-3 * ((3 + last) / 4)
        let weight = exp(-(last - 1) / floor)
        let expected = 10 * weight / (3 + weight)
        let position = try supplied([1, 1, 1, last], coordinates: [0, 0, 0, 10])
        #expect(abs(position - expected) < 1e-5)
    }

    @Test func coordinateNumeratorRetainsTheUnitBetweenLargeOppositeTerms() throws {
        // Equal memberships give the mean (2^53 + 1 − 2^53) / 3.
        let large: Float = 0x1p53
        let position = try supplied([0, 0, 0], coordinates: [large, 1, -large])
        #expect(Float(position).bitPattern == Float(1.0 / 3.0).bitPattern)
    }

    @Test func aFiniteSolvedBandwidthBelowTheRowFloorUsesTheFloor() throws {
        let high = 1.0001
        let floor = 1e-3 * (1 + high) / 2
        // At degree two, exp(-delta / sigma) = log₂(3) − 1 before the floor.
        let solved = -(high - 1) / log(log2(3.0) - 1)
        #expect(solved > 0 && solved < floor)
        let weight = exp(-(high - 1) / floor)
        let position = try supplied([1, high], coordinates: [0, 10])
        #expect(abs(position - 10 * weight / (1 + weight)) < 1e-6)
    }

    @Test func lowerEndpointWithinToleranceSetsThePlacementCoordinate() throws {
        let zeros = 14, positives = 16_370
        let target = log2(Double(zeros + positives) + 1)
        let tolerance = 1e-5 * target
        let epsilon = min(tolerance / 4, (target - Double(zeros)) / 2)
        // For equal unit deltas the lower endpoint contributes epsilon in total.
        #expect(abs(Double(zeros) + epsilon - target) <= tolerance)
        let expected = Float(epsilon / (Double(zeros) + epsilon))
        let distances = Array(repeating: 0.0, count: zeros) + Array(repeating: 1.0, count: positives)
        let position = try supplied(distances, coordinates: distances.map(Float.init))
        #expect(Float(position).bitPattern == expected.bitPattern)
    }
}
