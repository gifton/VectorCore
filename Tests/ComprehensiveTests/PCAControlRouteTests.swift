import Testing
@testable import VectorCore

@Suite struct PCAControlRouteTests {
    @Test func capturedTransformsMatchIndependentPublicCalls() throws {
        let fixture = PCAControlFixture.exactSmall
        let captured = try fixture.capture()
        let vectors = fixture.vectors()
        let model = try PCAModel.fit(vectors, components: fixture.shape.count, config: fixture.config)

        let single = try vectors.flatMap { try model.transform($0.toArray()) }
        let batch = try model.transform(vectors).flatMap { $0 }
        #expect(captured["single"] == single.map { UInt64($0.bitPattern) })
        #expect(captured["batch"] == batch.map { UInt64($0.bitPattern) })
    }

    @Test func alphaFixturesExerciseExactAndSketchFactorizations() throws {
        for fixture in PCAControlFixture.allCases {
            let calls = PCAFactorizationCalls()
            let provider = PCARecordingProvider(base: Operations.linearAlgebraProvider, calls: calls)
            _ = try Operations.$linearAlgebraProvider.withValue(provider) { try fixture.capture() }
            let (rows, columns, count) = fixture.shape
            let observed = calls.snapshot()
            switch fixture {
            case .exactSmall, .exactTall, .exactSquare:
                #expect(observed.svdRows == [rows, rows] && observed.qrCount == 0)
            case .sketchTall, .sketchLarge, .sketchWide, .uncentered, .noPower:
                let width = count + fixture.config.oversampling
                #expect(width < min(rows, columns))
                #expect(observed.svdRows == [width, width])
                #expect(observed.qrCount == (fixture == .noPower ? 2 : 10))
            }
            #expect(fixture.config.center == (fixture != .uncentered))
        }
    }
}
