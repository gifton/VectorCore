import Foundation

/// Placement-only rowLocalMembershipV1 calibration. The fit's fuzzy-set arithmetic
/// remains independent. UMAPPlacementCalibrationTests covers analytic roots,
/// ties, the row floor, Double extremes and nested-exponential saturation.
internal enum UMAPPlacementCalibration {
    struct Row {
        let rho: Double
        let preFloorLogBandwidth: Double
        let effectiveLogBandwidth: Double
        let target: Double
        let memberships: [Double]
    }

    static func calibrate(_ distances: ArraySlice<Double>, query: Int) throws -> Row {
        guard !distances.isEmpty else { throw VectorError.invalidData("Placement query row \(query) is empty") }
        var nearest = Double.infinity
        var maximum = 0.0
        for distance in distances {
            guard distance.isFinite, distance >= 0 else { throw failure(query, "invalid calibration distance") }
            if distance > 0 { nearest = min(nearest, distance) }
            maximum = max(maximum, distance)
        }
        let rho = nearest.isFinite ? nearest : 0
        let deltas = distances.map { max(0, $0 - rho) }
        let positiveLogs = deltas.filter { $0 > 0 }.map { Foundation.log($0) }
        let zeros = distances.count - positiveLogs.count
        let target = Foundation.log2(Double(distances.count) + 1)
        let preFloor: Double
        if Double(zeros) >= target {
            preFloor = -.infinity
        } else {
            preFloor = try solve(positiveLogs: positiveLogs, zeros: zeros, target: target, query: query)
        }
        var logFloor = -Double.infinity
        if maximum > 0 {
            var scaledSum = UMAPPlacementSum()
            for distance in distances { scaledSum.add(distance / maximum) }
            let scaledMean = scaledSum.value / Double(distances.count)
            guard scaledMean.isFinite, scaledMean > 0 else { throw failure(query, "row mean") }
            logFloor = Foundation.log(maximum) + Foundation.log(scaledMean) + Foundation.log(1e-3)
            guard logFloor.isFinite else { throw failure(query, "row floor") }
        }
        let effective = max(preFloor, logFloor)
        let weights = try deltas.map { try membership(delta: $0, logBandwidth: effective) }
        return Row(rho: rho, preFloorLogBandwidth: preFloor, effectiveLogBandwidth: effective,
                   target: target, memberships: weights)
    }

    private static func solve(positiveLogs: [Double], zeros: Int, target: Double, query: Int) throws -> Double {
        let tolerance = 1e-5 * max(1, target)
        let epsilon = min(tolerance / 4, (target - Double(zeros)) / 2)
        guard let minimum = positiveLogs.min(), let maximum = positiveLogs.max(), epsilon > 0 else {
            throw failure(query, "bandwidth bracket inputs")
        }
        var low = minimum - Foundation.log(-Foundation.log(epsilon / Double(positiveLogs.count)))
        var high = maximum + Foundation.log(2.0)
        guard low.isFinite, high.isFinite, low <= high else { throw failure(query, "bandwidth bracket") }
        func total(_ logBandwidth: Double) throws -> Double {
            var sum = UMAPPlacementSum()
            for logDelta in positiveLogs { sum.add(try nestedMembership(logDelta: logDelta, logBandwidth: logBandwidth)) }
            let value = Double(zeros) + sum.value
            guard value.isFinite else { throw failure(query, "membership sum") }
            return value
        }
        let lowValue = try total(low)
        if abs(lowValue - target) <= tolerance { return low }
        let highValue = try total(high)
        if abs(highValue - target) <= tolerance { return high }
        guard lowValue < target, highValue > target else { throw failure(query, "bandwidth bracket does not straddle target") }
        for _ in 0..<64 {
            let middle = low + (high - low) / 2
            let value = try total(middle)
            if abs(value - target) <= tolerance { return middle }
            if value > target { high = middle } else { low = middle }
        }
        throw failure(query, "bandwidth residual unmet after 64 bisections")
    }

    static func membership(delta: Double, logBandwidth: Double) throws -> Double {
        guard delta.isFinite, delta >= 0, logBandwidth.isFinite || logBandwidth == -.infinity else {
            throw UMAPChecked.failure("placement membership input")
        }
        if delta.isZero { return 1 }
        if logBandwidth == -.infinity { return 0 }
        return try nestedMembership(logDelta: Foundation.log(delta), logBandwidth: logBandwidth)
    }

    private static func nestedMembership(logDelta: Double, logBandwidth: Double) throws -> Double {
        // Positive infinity in the inner exponential is the defined zero-membership
        // limit, not a nonfinite output. Underflow to zero gives membership one.
        let inner = Foundation.exp(logDelta - logBandwidth)
        let value = Foundation.exp(-inner)
        guard value.isFinite, value >= 0, value <= 1 else {
            throw UMAPChecked.failure("placement exponential membership")
        }
        return value
    }

    static func weightedCoordinates(indices: ArraySlice<Int32>, weights: [Double], referenceCoordinates: [Float],
                                    dimensions: Int, query: Int) throws -> [Float] {
        guard dimensions > 0, referenceCoordinates.count % dimensions == 0,
              !indices.isEmpty, indices.count == weights.count else { throw failure(query, "weighted coordinate shape") }
        let referenceCount = referenceCoordinates.count / dimensions
        var denominator = UMAPPlacementSum()
        for (rank, index) in indices.enumerated() {
            guard index >= 0, Int(index) < referenceCount else { throw failure(query, "weighted reference index") }
            let weight = weights[rank]
            guard weight.isFinite, weight >= 0, weight <= 1 else { throw failure(query, "coordinate weight") }
            denominator.add(weight)
        }
        guard denominator.value.isFinite, denominator.value > 0 else { throw failure(query, "zero/nonfinite weight sum") }
        var result: [Float] = []
        result.reserveCapacity(dimensions)
        for axis in 0..<dimensions {
            var numerator = UMAPPlacementSum()
            var lower = Double.infinity, upper = -Double.infinity
            for (rank, index) in indices.enumerated() {
                let coordinate = Double(referenceCoordinates[Int(index) * dimensions + axis])
                guard coordinate.isFinite else { throw failure(query, "nonfinite reference coordinate") }
                lower = min(lower, coordinate)
                upper = max(upper, coordinate)
                numerator.add(weights[rank] * coordinate)
            }
            let mean = numerator.value / denominator.value
            guard mean.isFinite else { throw failure(query, "nonfinite weighted mean") }
            let coordinate = Float(min(upper, max(lower, mean)))
            guard coordinate.isFinite else { throw failure(query, "nonfinite Float coordinate") }
            result.append(coordinate)
        }
        return result
    }

    private static func failure(_ query: Int, _ stage: String) -> VectorError {
        UMAPChecked.failure("placement query row \(query): \(stage)")
    }
}
