import Testing
import VectorCore

@Suite("Dimension-generic normalization")
struct NormalizationMigrationTests {
    @Test func inferredIntermediateOnZero() throws {
        // Keep the binding free of result context. A chained get() can select a different overload.
        func infer<D: StaticDimension>(_ v: Vector<D>) -> Any {
            let result = v.normalized()
            return result
        }

        let zero = Vector<Dim2>()
        let inferred = try #require(infer(zero) as? Vector<Dim2>)
        #expect(inferred.toArray().map(\.bitPattern) == zero.toArray().map(\.bitPattern))
    }

    @Test func explicitNormalizationOnZero() {
        func check<D: StaticDimension>(_ v: Vector<D>) {
            let result: Result<Vector<D>, VectorError> = v.normalized()
            do {
                _ = try result.get()
                Issue.record("Checked normalization accepted a zero vector")
            } catch {
                #expect(error.kind == .invalidOperation)
            }

            let permissive = v.normalized(tolerance: 1e-6)
            #expect(permissive.toArray().map(\.bitPattern) == v.toArray().map(\.bitPattern))
        }

        check(Vector<Dim2>())
    }
}
