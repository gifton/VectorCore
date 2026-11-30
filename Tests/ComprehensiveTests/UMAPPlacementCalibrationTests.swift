import Foundation
import Testing
@testable import VectorCore

@Suite
struct UMAPPlacementCalibrationTests {
    @Test func singletonAndTiedRowsUseTheDeclaredLimit() throws {
        for distances: [Double] in [[0], [9], [0, 0, 0], [9, 9, 9]] {
            let row = try UMAPPlacementCalibration.calibrate(distances[...], query: 0)
            #expect(row.memberships.allSatisfy { $0.bitPattern == Double(1).bitPattern })
            #expect(row.preFloorLogBandwidth == -.infinity)
            if distances[0].isZero {
                #expect(row.rho.isZero && row.effectiveLogBandwidth == -.infinity)
            } else {
                #expect(row.rho.bitPattern == Double(9).bitPattern)
                #expect(abs(exp(row.effectiveLogBandwidth) - 0.009) < 1e-15)
            }
        }
    }

    @Test(arguments: [1e-200, 1.0, 1e200])
    func goldenRatioRowHasAnalyticMemberships(scale: Double) throws {
        // For deltas [0, 1, 2], t = exp(-1/sigma) solves t + t² = 1.
        let phi = (1 + sqrt(5.0)) / 2
        let expected = [1.0, 1 / phi, 1 / (phi * phi)]
        let distances = [scale, 2 * scale, 3 * scale]
        let row = try UMAPPlacementCalibration.calibrate(distances[...], query: 0)
        #expect(row.rho.bitPattern == scale.bitPattern)
        #expect(abs(row.memberships.reduce(0, +) - 2) <= 2e-5)
        for (actual, wanted) in zip(row.memberships, expected) { #expect(abs(actual - wanted) <= 2.1e-5) }
        #expect(abs((row.preFloorLogBandwidth - log(scale)) - log(1 / log(phi))) < 4e-5)
        #expect(row.preFloorLogBandwidth.bitPattern == row.effectiveLogBandwidth.bitPattern)
    }

    @Test func floorIsLocalAndCanChangeTheSolvedTarget() throws {
        let distances: [Double] = [1, 1, 1, 2]
        let row = try UMAPPlacementCalibration.calibrate(distances[...], query: 0)
        #expect(row.preFloorLogBandwidth == -.infinity)
        #expect(abs(exp(row.effectiveLogBandwidth) - 0.00125) < 1e-15)
        #expect(row.memberships == [1, 1, 1, 0])
        #expect(row.memberships.reduce(0, +) > row.target)

        let flat: [Double] = [.greatestFiniteMagnitude, 0, 1, 1, 1, 2, .leastNonzeroMagnitude]
        let embedded = try UMAPPlacementCalibration.calibrate(flat[2..<6], query: 99)
        #expect(embedded.rho.bitPattern == row.rho.bitPattern)
        #expect(embedded.effectiveLogBandwidth.bitPattern == row.effectiveLogBandwidth.bitPattern)
        #expect(embedded.memberships.map(\.bitPattern) == row.memberships.map(\.bitPattern))
    }

    @Test func doubleExtremesDoNotOverflowTheMeanOrBandwidthRepresentation() throws {
        let tiny = Double.leastNonzeroMagnitude, huge = Double.greatestFiniteMagnitude
        for distances in [[tiny, 2 * tiny, huge], [0, tiny, huge], [huge, huge, huge], [tiny, tiny, tiny]] {
            let row = try UMAPPlacementCalibration.calibrate(distances[...], query: 0)
            #expect(row.effectiveLogBandwidth.isFinite)
            #expect(row.memberships.contains(1))
            #expect(row.memberships.allSatisfy { $0.isFinite && $0 >= 0 && $0 <= 1 })
        }
        let underflowingFloor = try UMAPPlacementCalibration.calibrate([tiny, tiny, tiny][...], query: 0)
        #expect(underflowingFloor.effectiveLogBandwidth < log(tiny))
        #expect(underflowingFloor.memberships == [1, 1, 1])
    }

    @Test func nestedExponentialsHaveExplicitSaturationLimits() throws {
        #expect(try UMAPPlacementCalibration.membership(delta: 1, logBandwidth: -1000).isZero)
        #expect(try UMAPPlacementCalibration.membership(delta: .leastNonzeroMagnitude, logBandwidth: 1000) == 1)
        #expect(try UMAPPlacementCalibration.membership(delta: 0, logBandwidth: -.infinity) == 1)
        #expect(try UMAPPlacementCalibration.membership(delta: 1, logBandwidth: -.infinity).isZero)
        #expect(throws: VectorError.self) { try UMAPPlacementCalibration.membership(delta: .nan, logBandwidth: 0) }
    }

    @Test func weightedCoordinatesUseIndicesAndStayInTheFiniteConvexHull() throws {
        let indices: [Int32] = [99, 1, 0]
        let result = try UMAPPlacementCalibration.weightedCoordinates(indices: indices[1...], weights: [0.25, 0.75],
                                                                      referenceCoordinates: [0, 0, 8, 16], dimensions: 2, query: 0)
        #expect(result.map(\.bitPattern) == [Float(2), 4].map(\.bitPattern))
        let huge = Float.greatestFiniteMagnitude
        let pair: [Int32] = [0, 1]
        for coordinates: [Float] in [[huge, huge], [-huge, huge], [-huge, -huge]] {
            let output = try UMAPPlacementCalibration.weightedCoordinates(indices: pair[...], weights: [1, 1],
                                                                          referenceCoordinates: coordinates, dimensions: 1, query: 0)
            #expect(output[0].isFinite)
            #expect(output[0] >= coordinates.min()! && output[0] <= coordinates.max()!)
            let expected = coordinates[0].sign == coordinates[1].sign ? coordinates[0] : Float(0)
            #expect(output[0].bitPattern == expected.bitPattern)
        }
        let one: [Int32] = [0]
        let single = try UMAPPlacementCalibration.weightedCoordinates(indices: one[...], weights: [1],
                                                                      referenceCoordinates: [huge, -huge], dimensions: 2, query: 0)
        #expect(single.map(\.bitPattern) == [huge, -huge].map(\.bitPattern))
    }

    @Test func invalidCalibrationInputsThrowInsteadOfProducingFallbackCoordinates() {
        for distances: [Double] in [[], [-1], [.nan], [.infinity]] {
            #expect(throws: VectorError.self) { try UMAPPlacementCalibration.calibrate(distances[...], query: 3) }
        }
        let indices: [Int32] = [0]
        #expect(throws: VectorError.self) {
            try UMAPPlacementCalibration.weightedCoordinates(indices: indices[...], weights: [0],
                                                              referenceCoordinates: [1], dimensions: 1, query: 3)
        }
    }
}
