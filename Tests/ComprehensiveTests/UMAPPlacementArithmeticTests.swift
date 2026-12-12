import Foundation
import Testing
@testable import VectorCore

@Suite
struct UMAPPlacementArithmeticTests {
    // Independent implementation of the ordered recurrence in UMAP_Placement.md.
    private func sum(_ terms: [Double]) -> Double {
        var result = 0.0
        var error = 0.0
        for term in terms {
            let increment = term - error
            let next = result + increment
            error = (next - result) - increment
            result = next
        }
        return result
    }

    private func distance(_ a: [Float], _ b: [Float], metric: KNNGraph.Metric) -> Double {
        let u = a.map(Double.init), v = b.map(Double.init)
        if metric == .euclidean {
            let squares = zip(u, v).map { left, right in
                let difference = left - right
                return difference * difference
            }
            return sqrt(sum(squares))
        }
        let leftNorm = sqrt(sum(u.map { $0 * $0 }))
        let rightNorm = sqrt(sum(v.map { $0 * $0 }))
        let dot = sum(zip(u, v).map { ($0 / leftNorm) * ($1 / rightNorm) })
        return min(2, max(0, 1 - dot))
    }

    // This fixture has a unique minimum and a positive bandwidth root.
    private func weights(_ distances: [Double]) throws -> [Double] {
        let rho = try #require(distances.min())
        let deltas = distances.map { $0 - rho }
        let logs = deltas.filter { $0 > 0 }.map { log($0) }
        let zeros = Double(deltas.count - logs.count)
        let target = log2(Double(deltas.count) + 1)
        let tolerance = 1e-5 * target
        let epsilon = min(tolerance / 4, (target - zeros) / 2)
        var lower = try #require(logs.min()) - log(-log(epsilon / Double(logs.count)))
        var upper = try #require(logs.max()) + log(2.0)
        func residual(_ bandwidth: Double) -> Double {
            zeros + sum(logs.map { exp(-exp($0 - bandwidth)) }) - target
        }
        #expect(residual(lower) < -tolerance && residual(upper) > tolerance)
        var accepted: Double?
        for _ in 0..<64 {
            let midpoint = lower + (upper - lower) / 2
            let difference = residual(midpoint)
            if abs(difference) <= tolerance { accepted = midpoint; break }
            if difference < 0 { lower = midpoint } else { upper = midpoint }
        }
        let maximum = try #require(distances.max())
        let mean = sum(distances.map { $0 / maximum }) / Double(distances.count)
        let effective = try max(#require(accepted), log(maximum) + log(mean) + log(1e-3))
        return deltas.map { $0.isZero ? 1 : exp(-exp(log($0) - effective)) }
    }

    @Test func midpointOrderPreservesTheIndependentlyComputedMembershipWords() throws {
        let distances: [Double] = [0, 1, 11]
        let expected = try weights(distances)
        let actual = try UMAPPlacementCalibration.calibrate(distances[...], query: 0)
        #expect(actual.memberships.map(\.bitPattern) == expected.map(\.bitPattern))
    }

    @Test(arguments: [KNNGraph.Metric.euclidean, .cosine])
    func orderedArithmeticMatchesDistanceAndCoordinateWords(metric: KNNGraph.Metric) throws {
        func vector(_ row: Int) -> [Float] {
            (0..<96).map { column in
                let n = (row * 47 + column * 31 + row * column * 13) % 127 - 63
                return Float(n) / Float(1 + (row + column * 7) % 19)
            }
        }
        let queries = [vector(11), vector(17)]
        let references = (0..<9).map(vector)
        let map: [[Float]] = references.indices.map { [Float($0 * $0 - 17), Float(3 - $0)] }
        let referenceVectors = UMAPPlacementFixtures.rows(references)
        let queryVectors = UMAPPlacementFixtures.rows(queries)
        let degree = 5
        let graph = try BipartiteKNNGraph.bruteForce(queryVectors, referenceVectors: referenceVectors,
                                                     neighbors: degree, metric: metric)
        let actual = try Operations.umapPlacementStart(queryVectors, referenceVectors: referenceVectors,
            referenceCoordinates: map.flatMap { $0 }, config: .init(neighbors: degree, metric: metric))
        for (row, query) in queries.enumerated() {
            let distances = references.map { distance(query, $0, metric: metric) }
            let nearest = distances.indices.sorted { (distances[$0], $0) < (distances[$1], $1) }.prefix(degree)
            let ordered = nearest.map { distances[$0] }
            let range = graph.neighborRange(of: row)
            #expect(Array(graph.neighborIndices[range]) == nearest.map(Int32.init))
            #expect(graph.distances[range].map(\.bitPattern) == ordered.map(\.bitPattern))
            let memberships = try weights(ordered)
            let calibrated = try UMAPPlacementCalibration.calibrate(ordered[...], query: row)
            #expect(calibrated.memberships.map(\.bitPattern) == memberships.map(\.bitPattern))
            let denominator = sum(memberships)
            for axis in 0..<2 {
                let values = nearest.map { Double(map[$0][axis]) }
                let center = sum(zip(values, memberships).map(*)) / denominator
                let bounded = try min(#require(values.max()), max(#require(values.min()), center))
                #expect(actual.coordinates[row * 2 + axis].bitPattern == Float(bounded).bitPattern)
            }
        }
    }
}
