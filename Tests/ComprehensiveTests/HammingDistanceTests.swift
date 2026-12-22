import Testing
import VectorCore

@Suite struct HammingDistanceTests {
    @Test func roundsOnlyTheFinalMismatchCount() {
        let boundary = 1 << 24
        let width = boundary + 3
        let a = DynamicVector(dimension: width, repeating: -1)
        var b = DynamicVector(dimension: width, repeating: 1)
        let metric = HammingDistance()

        // Reuse one pair, turning one more trailing mismatch into a match each time.
        // At 2^24 + 3 the tie rounds up, at +2 the count is exact, and at +1 the tie rounds down.
        for mismatches in stride(from: width, through: boundary - 1, by: -1) {
            if mismatches < width { b[mismatches] = -1 }
            let actual = metric.distance(a, b)
            #expect(actual.bitPattern == Float(mismatches).bitPattern, "\(mismatches) mismatches")
        }
    }

    @Test func strictThresholdAndBatchDispatch() {
        let metric: any DistanceMetric<Float> = HammingDistance(threshold: -1)
        let query = DynamicVector([-1, 0, -2, -.infinity, .infinity, 1])
        let other = DynamicVector([0, -1, -1.5, .infinity, .infinity, -2])
        let lateNaN = DynamicVector([0, -1, -1.5, .infinity, .infinity, .nan])

        #expect(metric.distance(query, other).bitPattern == Float(4).bitPattern)
        #expect(metric.distance(lateNaN, query).bitPattern == Float.nan.bitPattern)
        let batch = metric.batchDistance(query: query, candidates: [other, lateNaN, query])
        #expect(batch.map(\.bitPattern) == [Float(4).bitPattern, Float.nan.bitPattern, Float.zero.bitPattern])
    }

    @Test func defaultThresholdAndEmptyInputs() {
        let metric = HammingDistance()
        let equal = DynamicVector([0.5])
        #expect(metric.distance(equal, DynamicVector([Float(0.5).nextUp])).bitPattern == Float(1).bitPattern)
        let empty = DynamicVector()
        #expect(metric.distance(empty, empty).bitPattern == Float.zero.bitPattern)
        #expect(metric.batchDistance(query: empty, candidates: [empty]).map(\.bitPattern) == [Float.zero.bitPattern])
        #expect(metric.batchDistance(query: empty, candidates: []).isEmpty)
    }
}
