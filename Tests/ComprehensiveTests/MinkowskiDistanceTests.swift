import Foundation
import Testing
import VectorCore

@Suite struct MinkowskiDistanceTests {
    @Test(arguments: [Float(0x1p32), Float(0x1p-40)])
    func fourthPowersPreserveNearestNeighbor(near: Float) {
        // In one dimension the exact distance is |x|. A spurious tie selects the farther row.
        let metric = MinkowskiDistance(p: 4)
        let query = DynamicVector([0])
        let far = DynamicVector([2 * near])
        let close = DynamicVector([near])
        #expect(metric.distance(query, close).bitPattern == near.bitPattern)
        #expect(metric.distance(query, far).bitPattern == (2 * near).bitPattern)

        let nearest = TopKSelection.nearest(k: 1, query: query, candidates: [far, close], metric: metric)
        #expect(nearest.indices == [1])
        #expect(nearest.distances.map(\.bitPattern) == [near.bitPattern])

        let collection = OrderedPair(far: far, close: close)
        let result = collection.search(query: query, k: 1, metric: metric)
        #expect(result.ids == [99])
        #expect(result.distances.map(\.bitPattern) == [near.bitPattern])
    }

    @Test(arguments: [Float(1.5), 3, 4])
    func ordinaryRanksAndTies(p: Float) {
        let query = DynamicVector([2, -1])
        let rows = [[5, 2], [2, 3], [2, -5], [3, -1]].map { DynamicVector($0) }
        // Direct Double powers are safe here. Rows 1 and 2 tie at 4 and keep index order.
        let diagonal = pow(2 * pow(3.0, Double(p)), 1 / Double(p))
        let expected: [Float] = [Float(diagonal), 4, 4, 1]
        let order = diagonal < 4 ? [3, 0, 1, 2] : [3, 1, 2, 0]
        let result = TopKSelection.nearest(k: rows.count, query: query, candidates: rows, metric: MinkowskiDistance(p: p))
        #expect(result.indices == order)
        #expect(result.distances.count == order.count)
        for (index, distance) in zip(order, result.distances) {
            #expect(abs(distance - expected[index]) <= expected[index].ulp)
        }
    }

    @Test func mixedScalesAndWidenedSubtraction() {
        let metric = MinkowskiDistance(p: 4)
        let input: [Float] = [0x1p32, -0x1p31, 0x1p-40]
        let sum = input.reduce(0.0) { $0 + pow(Double($1), 4.0) }
        let expected = Float(pow(sum, 0.25))
        let actual = metric.distance(DynamicVector(input), DynamicVector(dimension: 3))
        #expect(abs(actual - expected) <= expected.ulp)

        // The first difference is halfway between 1 and its successor. The second pushes the norm above it.
        // Subtracting in Float first rounds the midpoint down and loses that distinction.
        let rounded = metric.distance(DynamicVector([1, 0]), DynamicVector([-0x1p-24, 0x1p-6]))
        #expect(rounded.bitPattern == Float(1).nextUp.bitPattern)
    }

    @Test func finiteExponentAndMagnitudeExtremes() {
        let zero = DynamicVector([0])
        for p: Float in [Float(1).nextUp, 1.5, 3, 2048, .greatestFiniteMagnitude] {
            let metric = MinkowskiDistance(p: p)
            for x: Float in [.leastNonzeroMagnitude, .leastNormalMagnitude, .greatestFiniteMagnitude] {
                #expect(metric.distance(zero, DynamicVector([-x])).bitPattern == x.bitPattern, "p=\(p), x=\(x)")
            }
        }
        // Factoring the two equal terms gives 2 * 2^(1/2048) even though 2^2048 overflows Double.
        let expected = Float(2 * pow(2.0, 1.0 / 2048))
        let actual = MinkowskiDistance(p: 2048).distance(DynamicVector([0, 0]), DynamicVector([2, 2]))
        #expect(abs(actual - expected) <= expected.ulp)
    }

    @Test func exceptionalDifferencesAndFinalOverflow() {
        let metric = MinkowskiDistance(p: 4)
        let limit = Float.greatestFiniteMagnitude
        let pair = DynamicVector([limit, limit])
        #expect(metric.distance(DynamicVector(), DynamicVector()).bitPattern == Float.zero.bitPattern)
        #expect(metric.distance(pair, pair).bitPattern == Float.zero.bitPattern)
        #expect(metric.distance(pair, DynamicVector([0, 0])).bitPattern == Float.infinity.bitPattern)
        #expect(metric.distance(DynamicVector([limit]), DynamicVector([-limit])).bitPattern == Float.infinity.bitPattern)
        #expect(metric.distance(DynamicVector([.infinity]), DynamicVector([-.infinity])).bitPattern == Float.infinity.bitPattern)
        let infinite = DynamicVector([.infinity, -.infinity])
        #expect(metric.distance(infinite, DynamicVector([0, .nan])).isNaN)
        #expect(metric.distance(infinite, DynamicVector([0, -.infinity])).isNaN)
    }

    @Test func legacyQuasiNorm() {
        // Compatibility example outside the metric domain. (sqrt(1) + sqrt(4))^2 = 9.
        let value = MinkowskiDistance(p: 0.5).distance(DynamicVector([0, 0]), DynamicVector([1, 4]))
        #expect(value.bitPattern == Float(9).bitPattern)
    }
}

private struct OrderedPair: VectorCollection {
    let far: DynamicVector
    let close: DynamicVector
    let allIDs = [42, 99]
    let dimension = 1
    var count: Int { allIDs.count }

    func vector(for id: Int) -> DynamicVector? {
        switch id {
        case 42: far
        case 99: close
        default: nil
        }
    }
}
