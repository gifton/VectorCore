import Testing
@testable import VectorCore

@Suite struct BorrowedRowTests {
    @Test(arguments: [1, 3])
    func rejectsBorrowMismatch(actual: Int) throws {
        // Deliberately violate VectorProtocol's count contract using genuine array borrows.
        let invalid = PlacementAccessVector(Array(repeating: 1, count: actual), witness: PlacementAccessWitness(), reportedCount: 2)
        let rows = [PlacementAccessVector([1, 2]), invalid, PlacementAccessVector([3, 1])]
        let message = "row 1 buffer count disagrees with dimension"
        UMAPPlacementFixtures.errorContains(message) { _ = try PCAModel.fit(rows, components: 1) }
        UMAPPlacementFixtures.errorContains(message) { _ = try PCAModel.fit(rows, varianceTarget: 0.5, maxComponents: 1) }

        let model = try PCAModel.fit([rows[0], rows[2]], components: 1)
        UMAPPlacementFixtures.errorContains(message) { _ = try model.transform(rows) }
        for metric in [KNNGraph.Metric.euclidean, .cosine] {
            UMAPPlacementFixtures.errorContains(message) { _ = try KNNGraph.bruteForce(rows, neighbors: 1, metric: metric) }
        }
    }

    @Test func validatesAllShapesBeforeBorrowing() throws {
        let witness = PlacementAccessWitness()
        let rows = [PlacementAccessVector([.nan, 1], witness: witness), PlacementAccessVector([2], witness: witness)]
        do {
            _ = try PCAModel.flattenColumnMajor(rows, count: rows.count, dimension: 2)
            Issue.record("Accepted a ragged row")
        } catch let error as VectorError {
            #expect(error.kind == .dimensionMismatch)
        }
        #expect(witness.snapshot["borrow"] == nil)
    }
}
